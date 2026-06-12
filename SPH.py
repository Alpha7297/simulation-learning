import numpy as np
import taichi as ti
ti.init(arch=ti.cpu)
vec2=ti.types.vector(2,dtype=ti.f32)

GRID_SIZE=16
GRID_HEI=20
GRID_WID=32
SUBSTEPS=1
SCREEN_W=GRID_WID*GRID_SIZE
SCREEN_H=GRID_HEI*GRID_SIZE
PADDING=10
WALL_THICKNESS=2
INIT_LIQUID_HEI=10
INIT_LIQUID_WID=16
PARTICLES_PER_CELL=4
PARTICLES_PER_CELL_AXIS=2
MAX_NUM_PARTICLES=5000
BOUNDARY_LAYERS=3
ETA=1e-5
EPS=1e-6
H=GRID_SIZE
PARTICLE_SPACING=GRID_SIZE/PARTICLES_PER_CELL_AXIS
PARTICLE_MASS=PARTICLE_SPACING*PARTICLE_SPACING
GAMMA=7.0
PRESSURE_K=20000.0
FRAME_DT=1.0/60.0
MAX_SPEED=1000.0
COLLISION_EPS=1e-3
PI=3.141592653589793

dt=ti.field(dtype=ti.f32,shape=())
f_ext=ti.Vector.field(2,dtype=ti.f32,shape=())
particle_pos=ti.Vector.field(2,dtype=ti.f32,shape=MAX_NUM_PARTICLES)
particle_vel=ti.Vector.field(2,dtype=ti.f32,shape=MAX_NUM_PARTICLES)
particle_acc=ti.Vector.field(2,dtype=ti.f32,shape=MAX_NUM_PARTICLES)
particle_rho=ti.field(dtype=ti.f32,shape=MAX_NUM_PARTICLES)
particle_pressure=ti.field(dtype=ti.f32,shape=MAX_NUM_PARTICLES)
particle_type=ti.field(dtype=ti.i32,shape=MAX_NUM_PARTICLES)
particle_valid=ti.field(dtype=ti.i32,shape=MAX_NUM_PARTICLES)
particle_num=ti.field(dtype=ti.i32,shape=())
fluid_num=ti.field(dtype=ti.i32,shape=())
rest_rho=ti.field(dtype=ti.f32,shape=())

@ti.func
def W(r:ti.f32):
    q=r/H
    ret=0.0
    coef=10.0/(7.0*PI*H*H)
    if q<=1.0:
        ret=coef*(1.0-1.5*q*q+0.75*q*q*q)
    elif q<=2.0:
        t=2.0-q
        ret=coef*0.25*t*t*t
    return ret

@ti.func
def dW(r:ti.f32):
    q=r/H
    ret=0.0
    coef=10.0/(7.0*PI*H*H*H)
    if q<=1.0:
        ret=coef*(-3.0*q+2.25*q*q)
    elif q<=2.0:
        t=2.0-q
        ret=coef*(-0.75*t*t)
    return ret

@ti.kernel
def init_particles():
    particle_num[None]=0
    fluid_num[None]=0
    rest_rho[None]=1.0
    f_ext[None]=ti.Vector([0.0,100.0])
    dt[None]=FRAME_DT
    start_x=(GRID_WID-INIT_LIQUID_WID)//2
    start_y=(GRID_HEI-INIT_LIQUID_HEI)//2
    for x in range(INIT_LIQUID_WID):
        for y in range(INIT_LIQUID_HEI):
            cell_x=start_x+x
            cell_y=start_y+y
            for px in ti.static(range(PARTICLES_PER_CELL_AXIS)):
                for py in ti.static(range(PARTICLES_PER_CELL_AXIS)):
                    p=ti.atomic_add(particle_num[None],1)
                    if p<MAX_NUM_PARTICLES:
                        pos=ti.Vector([(cell_x+0.25+0.5*px)*GRID_SIZE,(cell_y+0.25+0.5*py)*GRID_SIZE])
                        particle_pos[p]=pos
                        particle_vel[p]=ti.Vector([0.0,0.0])
                        particle_acc[p]=ti.Vector([0.0,0.0])
                        particle_rho[p]=0.0
                        particle_pressure[p]=0.0
                        particle_type[p]=0
                        particle_valid[p]=1
    fluid_num[None]=particle_num[None]
    min_x=WALL_THICKNESS*GRID_SIZE
    max_x=(GRID_WID-WALL_THICKNESS)*GRID_SIZE
    min_y=WALL_THICKNESS*GRID_SIZE
    max_y=(GRID_HEI-WALL_THICKNESS)*GRID_SIZE
    y_cnt=ti.cast((max_y-min_y)/PARTICLE_SPACING,ti.i32)
    x_cnt=ti.cast((max_x-min_x)/PARTICLE_SPACING,ti.i32)
    for layer in range(BOUNDARY_LAYERS):
        wall_x=min_x-(ti.cast(layer,ti.f32)+0.5)*PARTICLE_SPACING
        for j in range(y_cnt):
            p=ti.atomic_add(particle_num[None],1)
            if p<MAX_NUM_PARTICLES:
                particle_pos[p]=ti.Vector([wall_x,min_y+(ti.cast(j,ti.f32)+0.5)*PARTICLE_SPACING])
                particle_vel[p]=ti.Vector([0.0,0.0])
                particle_acc[p]=ti.Vector([0.0,0.0])
                particle_rho[p]=0.0
                particle_pressure[p]=0.0
                particle_type[p]=1
                particle_valid[p]=1
        wall_x=max_x+(ti.cast(layer,ti.f32)+0.5)*PARTICLE_SPACING
        for j in range(y_cnt):
            p=ti.atomic_add(particle_num[None],1)
            if p<MAX_NUM_PARTICLES:
                particle_pos[p]=ti.Vector([wall_x,min_y+(ti.cast(j,ti.f32)+0.5)*PARTICLE_SPACING])
                particle_vel[p]=ti.Vector([0.0,0.0])
                particle_acc[p]=ti.Vector([0.0,0.0])
                particle_rho[p]=0.0
                particle_pressure[p]=0.0
                particle_type[p]=1
                particle_valid[p]=1
        wall_y=max_y+(ti.cast(layer,ti.f32)+0.5)*PARTICLE_SPACING
        for i in range(x_cnt):
            p=ti.atomic_add(particle_num[None],1)
            if p<MAX_NUM_PARTICLES:
                particle_pos[p]=ti.Vector([min_x+(ti.cast(i,ti.f32)+0.5)*PARTICLE_SPACING,wall_y])
                particle_vel[p]=ti.Vector([0.0,0.0])
                particle_acc[p]=ti.Vector([0.0,0.0])
                particle_rho[p]=0.0
                particle_pressure[p]=0.0
                particle_type[p]=1
                particle_valid[p]=1
        for side_layer in range(BOUNDARY_LAYERS):
            wall_x=min_x-(ti.cast(side_layer,ti.f32)+0.5)*PARTICLE_SPACING
            p=ti.atomic_add(particle_num[None],1)
            if p<MAX_NUM_PARTICLES:
                particle_pos[p]=ti.Vector([wall_x,wall_y])
                particle_vel[p]=ti.Vector([0.0,0.0])
                particle_acc[p]=ti.Vector([0.0,0.0])
                particle_rho[p]=0.0
                particle_pressure[p]=0.0
                particle_type[p]=1
                particle_valid[p]=1
            wall_x=max_x+(ti.cast(side_layer,ti.f32)+0.5)*PARTICLE_SPACING
            p=ti.atomic_add(particle_num[None],1)
            if p<MAX_NUM_PARTICLES:
                particle_pos[p]=ti.Vector([wall_x,wall_y])
                particle_vel[p]=ti.Vector([0.0,0.0])
                particle_acc[p]=ti.Vector([0.0,0.0])
                particle_rho[p]=0.0
                particle_pressure[p]=0.0
                particle_type[p]=1
                particle_valid[p]=1
    for i in range(particle_num[None],MAX_NUM_PARTICLES):
        particle_valid[i]=0

@ti.kernel
def compute_density_pressure():
    for i in range(MAX_NUM_PARTICLES):
        if particle_valid[i]:
            rho=0.0
            pi=particle_pos[i]
            for j in range(MAX_NUM_PARTICLES):
                if particle_valid[j]:
                    r=(pi-particle_pos[j]).norm()
                    if r<2.0*H:
                        rho+=PARTICLE_MASS*W(r)
            particle_rho[i]=ti.max(rho,EPS)
    rho0=ti.max(rest_rho[None],EPS)
    for i in range(MAX_NUM_PARTICLES):
        if particle_valid[i]:
            ratio=particle_rho[i]/rho0
            pressure=PRESSURE_K/GAMMA*(ti.pow(ratio,GAMMA)-1.0)
            particle_pressure[i]=ti.max(0.0,pressure)

@ti.kernel
def compute_rest_density():
    rho_sum=0.0
    for i in range(MAX_NUM_PARTICLES):
        if particle_valid[i] and particle_type[i]==0:
            rho_sum+=particle_rho[i]
    rest_rho[None]=1.0
    if fluid_num[None]>0:
        rest_rho[None]=ti.max(rho_sum/fluid_num[None],EPS)

@ti.kernel
def compute_acceleration():
    for i in range(MAX_NUM_PARTICLES):
        if particle_valid[i] and particle_type[i]==0:
            acc=f_ext[None]
            pi=particle_pos[i]
            vi=particle_vel[i]
            rhoi=ti.max(particle_rho[i],EPS)
            pi_pressure=particle_pressure[i]
            for j in range(MAX_NUM_PARTICLES):
                if particle_valid[j] and i!=j:
                    rij=pi-particle_pos[j]
                    r=rij.norm()
                    if r>EPS and r<2.0*H:
                        grad=dW(r)*rij/r
                        rhoj=ti.max(particle_rho[j],EPS)
                        pj_pressure=particle_pressure[j]
                        pressure_term=pi_pressure/(rhoi*rhoi)+pj_pressure/(rhoj*rhoj)
                        acc+=-PARTICLE_MASS*pressure_term*grad
                        if particle_type[j]==0:
                            acc+=ETA*PARTICLE_MASS*(particle_vel[j]-vi)/rhoj*W(r)
            particle_acc[i]=acc

@ti.kernel
def update_pos(dt:ti.f32):
    min_x=WALL_THICKNESS*GRID_SIZE+COLLISION_EPS
    max_x=(GRID_WID-WALL_THICKNESS)*GRID_SIZE-COLLISION_EPS
    min_y=WALL_THICKNESS*GRID_SIZE+COLLISION_EPS
    max_y=(GRID_HEI-WALL_THICKNESS)*GRID_SIZE-COLLISION_EPS
    for i in range(MAX_NUM_PARTICLES):
        if particle_valid[i] and particle_type[i]==0:
            vel=particle_vel[i]+dt*particle_acc[i]
            speed=vel.norm()
            if speed>MAX_SPEED:
                vel=vel/speed*MAX_SPEED
            pos=particle_pos[i]+dt*vel
            if pos[0]<min_x:
                pos[0]=min_x
                if vel[0]<0.0:
                    vel[0]=0.0
            if pos[0]>max_x:
                pos[0]=max_x
                if vel[0]>0.0:
                    vel[0]=0.0
            if pos[1]<min_y:
                pos[1]=min_y
                if vel[1]<0.0:
                    vel[1]=0.0
            if pos[1]>max_y:
                pos[1]=max_y
                if vel[1]>0.0:
                    vel[1]=0.0
            particle_vel[i]=vel
            particle_pos[i]=pos

def init():
    init_particles()
    compute_density_pressure()
    compute_rest_density()
    compute_density_pressure()

def simulation_substep(dt_value):
    compute_density_pressure()
    compute_acceleration()
    update_pos(dt_value)

def pressure_to_color(p,pmin,pmax):
    if pmax-pmin<EPS:
        return 0x2F80ED
    t=(p-pmin)/(pmax-pmin)
    t=max(0.0,min(1.0,t))
    r=47+int(208*t)
    g=128+int(72*t)
    b=237-int(237*t)
    return (r<<16)+(g<<8)+b

def world_to_screen(points):
    scale_x=1.0/(GRID_WID+2*PADDING)
    scale_y=1.0/(GRID_HEI+2*PADDING)
    out=np.empty_like(points,dtype=np.float32)
    out[:,0]=(points[:,0]/GRID_SIZE+PADDING)*scale_x
    out[:,1]=1.0-(points[:,1]/GRID_SIZE+PADDING)*scale_y
    return out

def render(gui):
    fluid_count=fluid_num[None]
    total_count=particle_num[None]
    pos=particle_pos.to_numpy()[:total_count]
    ptype=particle_type.to_numpy()[:total_count]
    pressure=particle_pressure.to_numpy()[:total_count]
    air_color=0xFFFFFF
    wall_color=0x8B5A2B
    edge_color=0x000000
    gui.clear(air_color)
    inv_w=1.0/(GRID_WID+2*PADDING)
    inv_h=1.0/(GRID_HEI+2*PADDING)
    border=np.array([
        [PADDING*inv_w,1.0-PADDING*inv_h],
        [(PADDING+GRID_WID)*inv_w,1.0-PADDING*inv_h],
        [(PADDING+GRID_WID)*inv_w,1.0-(PADDING+GRID_HEI)*inv_h],
        [PADDING*inv_w,1.0-(PADDING+GRID_HEI)*inv_h],
    ],dtype=np.float32)
    gui.lines(border,np.roll(border,-1,axis=0),radius=2,color=edge_color)
    if total_count>fluid_count:
        bpos=world_to_screen(pos[ptype==1])
        if len(bpos)>0:
            gui.circles(bpos,radius=2,color=wall_color)
    if fluid_count>0:
        fpos=world_to_screen(pos[:fluid_count])
        fpressure=pressure[:fluid_count]
        pmax=max(float(fpressure.max()),EPS)
        colors=np.array([pressure_to_color(float(p),0.0,pmax) for p in fpressure],dtype=np.uint32)
        gui.circles(fpos,radius=2,color=colors)

if __name__=="__main__":
    init()
    gui=ti.GUI("SPH",res=(SCREEN_W,SCREEN_H))
    while gui.running:
        sub_dt=dt[None]/SUBSTEPS
        for _ in range(SUBSTEPS):
            simulation_substep(sub_dt)
        render(gui)
        gui.show()
