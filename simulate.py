import taichi as ti
ti.init(arch=ti.cpu)

MODULUS=20000.0
POISSON=0.2
SUBSTEPS=100
FLIP_RATIO=0.5
PARTICLE_SPACING=0.01
TABLE_TOP_COL=30
TABLE_TOP_ROW=10
TABLE_LEG_COL=10
TABLE_LEG_ROW=10
TABLE_TOP_PARTICLES=TABLE_TOP_COL*TABLE_TOP_ROW
TABLE_LEG_PARTICLES=TABLE_LEG_COL*TABLE_LEG_ROW
NUM_PARTICLES=TABLE_TOP_PARTICLES+2*TABLE_LEG_PARTICLES
DENSITY=1000.0
V0=PARTICLE_SPACING*PARTICLE_SPACING
M0=DENSITY*V0
MU=MODULUS/(2*(1+POISSON))
LAMBDA=MODULUS*POISSON/((1+POISSON)*(1-2*POISSON))
GROUND=0.299
RESTITUTION=0.7
GRAVITY=9.8
DAMPING=0.7

GRID_SIZE=0.014
GRID_LEN=160
GRID_HEI=160
NUM_GRIDS=GRID_LEN*GRID_HEI


DeltaT=ti.field(dtype=ti.f32,shape=())
grid_idx=ti.field(dtype=ti.i32,shape=NUM_PARTICLES)
particle_pos=ti.Vector.field(2,dtype=ti.f32,shape=NUM_PARTICLES)
particle_vel=ti.Vector.field(2,dtype=ti.f32,shape=NUM_PARTICLES)
particle_dvel=ti.Matrix.field(2,2,dtype=ti.f32,shape=NUM_PARTICLES)
particle_F=ti.Matrix.field(2,2,dtype=ti.f32,shape=NUM_PARTICLES)
particle_P=ti.Matrix.field(2,2,dtype=ti.f32,shape=NUM_PARTICLES)
particle_mass=ti.field(dtype=ti.f32,shape=NUM_PARTICLES)
grid_vel=ti.Vector.field(2,dtype=ti.f32,shape=NUM_GRIDS)
grid_vel_old=ti.Vector.field(2,dtype=ti.f32,shape=NUM_GRIDS)
grid_f=ti.Vector.field(2,dtype=ti.f32,shape=NUM_GRIDS)
grid_mass=ti.field(dtype=ti.f32,shape=NUM_GRIDS)
grid_pos=ti.Vector.field(2,dtype=ti.f32,shape=NUM_GRIDS)

@ti.kernel
def init():
    origin=ti.Vector([0.855,1.105])
    center=origin+0.5*PARTICLE_SPACING*ti.Vector([TABLE_TOP_COL-1,TABLE_TOP_ROW+TABLE_LEG_ROW-1])
    c=ti.cos(0.1*ti.math.pi)
    s=ti.sin(0.1*ti.math.pi)
    for i in range(NUM_GRIDS):
        x=i%GRID_LEN
        y=i//GRID_LEN
        grid_pos[i]=ti.Vector([x*GRID_SIZE,y*GRID_SIZE])
        grid_vel[i]=ti.Vector([0.0,0.0])
        grid_vel_old[i]=ti.Vector([0.0,0.0])
        grid_f[i]=ti.Vector([0.0,0.0])
        grid_mass[i]=0.0
    for i in range(NUM_PARTICLES):
        x=0
        y=0
        if i<TABLE_TOP_PARTICLES:
            x=i%TABLE_TOP_COL
            y=i//TABLE_TOP_COL+TABLE_LEG_ROW
        else:
            leg_i=i-TABLE_TOP_PARTICLES
            if leg_i<TABLE_LEG_PARTICLES:
                x=leg_i%TABLE_LEG_COL
                y=leg_i//TABLE_LEG_COL
            else:
                leg_i-=TABLE_LEG_PARTICLES
                x=leg_i%TABLE_LEG_COL+TABLE_TOP_COL-TABLE_LEG_COL
                y=leg_i//TABLE_LEG_COL
        pos=origin+PARTICLE_SPACING*ti.Vector([x,y])
        local=pos-center
        particle_pos[i]=center+ti.Vector([c*local[0]-s*local[1],s*local[0]+c*local[1]])
        particle_vel[i]=ti.Vector([0.0,0.0])
        particle_dvel[i]=ti.Matrix([[0.0,0.0],[0.0,0.0]])
        particle_F[i]=ti.Matrix([[1.0,0.0],[0.0,1.0]])
        particle_P[i]=ti.Matrix([[0.0,0.0],[0.0,0.0]])
        particle_mass[i]=M0
        grid_idx[i]=int(particle_pos[i][1]/GRID_SIZE)*GRID_LEN+int(particle_pos[i][0]/GRID_SIZE)

@ti.func
def kernel_func(r):
    r=ti.abs(r)
    ret=0.0
    if r<0.5:
        ret=0.75-r*r
    elif r<1.5:
        ret=0.5*(1.5-r)*(1.5-r)
    return ret

@ti.func
def dkernel_func(r):
    ret=0.0
    if -0.5<r<0.5:
        ret=-2*r
    elif 0.5<=r<1.5:
        ret=r-1.5
    elif -1.5<r<=-0.5:
        ret=r+1.5
    return ret

@ti.kernel
def update_pos(dt:ti.f32):
    for i in range(NUM_PARTICLES):
        particle_pos[i]+=dt*particle_vel[i]
        if particle_pos[i][1]<GROUND:
            particle_pos[i][1]=GROUND
        grid_idx[i]=int(particle_pos[i][1]/GRID_SIZE)*GRID_LEN+int(particle_pos[i][0]/GRID_SIZE)
        F=particle_F[i]+dt*particle_dvel[i]@particle_F[i]
        J=F.determinant()
        LogJ=ti.log(J)
        particle_F[i]=F
        particle_P[i]=ti.Matrix([
            [MU*F[0,0]-F[1,1]*(MU-LAMBDA*LogJ)/J,
             MU*F[0,1]+F[1,0]*(MU-LAMBDA*LogJ)/J],
            [MU*F[1,0]+F[0,1]*(MU-LAMBDA*LogJ)/J,
             MU*F[1,1]-F[0,0]*(MU-LAMBDA*LogJ)/J],
        ])
        
@ti.kernel
def P2G():
    for i in range(NUM_GRIDS):
        grid_vel[i]=ti.Vector([0.0,0.0])
        grid_mass[i]=0.0
        grid_f[i]=ti.Vector([0.0,0.0])
    for i in range(NUM_PARTICLES):
        base_x=int(particle_pos[i][0]/GRID_SIZE-0.5)
        base_y=int(particle_pos[i][1]/GRID_SIZE-0.5)
        for ox,oy in ti.static(ti.ndrange(3,3)):
            gx=base_x+ox
            gy=base_y+oy
            if 0<=gx<GRID_LEN and 0<=gy<GRID_HEI:
                idx=gy*GRID_LEN+gx
                r=particle_pos[i]-grid_pos[idx]
                weight=kernel_func(r[0]/GRID_SIZE)*kernel_func(r[1]/GRID_SIZE)
                grid_vel[idx]+=particle_mass[i]*weight*particle_vel[i]
                grid_mass[idx]+=particle_mass[i]*weight
                dN=ti.Vector([dkernel_func(r[0]/GRID_SIZE)*kernel_func(r[1]/GRID_SIZE),
                              dkernel_func(r[1]/GRID_SIZE)*kernel_func(r[0]/GRID_SIZE)])
                PFt=particle_P[i]@particle_F[i].transpose()
                grid_f[idx]-=V0*(PFt@dN)/GRID_SIZE
    for i in range(NUM_GRIDS):
        if grid_mass[i]>0.0:
            grid_vel[i]=grid_vel[i]/grid_mass[i]

@ti.kernel
def save_grid_vel():
    for i in range(NUM_GRIDS):
        grid_vel_old[i]=grid_vel[i]
        
@ti.kernel
def update_grid_vel(dt:ti.f32):
    for i in range(NUM_GRIDS):
        if grid_mass[i]>0.0:
            grid_vel[i]+=dt*(grid_f[i]/grid_mass[i]+ti.Vector([0.0,-GRAVITY]))

@ti.kernel
def apply_particle_ground_contact(dt:ti.f32):
    for i in range(NUM_PARTICLES):
        base_x=int(particle_pos[i][0]/GRID_SIZE-0.5)
        base_y=int(particle_pos[i][1]/GRID_SIZE-0.5)
        contact_v=ti.Vector([0.0,0.0])
        for ox,oy in ti.static(ti.ndrange(3,3)):
            gx=base_x+ox
            gy=base_y+oy
            if 0<=gx<GRID_LEN and 0<=gy<GRID_HEI:
                idx=gy*GRID_LEN+gx
                r=particle_pos[i]-grid_pos[idx]
                weight=kernel_func(r[0]/GRID_SIZE)*kernel_func(r[1]/GRID_SIZE)
                contact_v+=weight*grid_vel[idx]
        pred_y=particle_pos[i][1]+dt*contact_v[1]
        if pred_y<GROUND and contact_v[1]<0.0:
            impulse_y=particle_mass[i]*((-RESTITUTION*contact_v[1])-contact_v[1])
            impulse_x=particle_mass[i]*(DAMPING-1.0)*contact_v[0]
            for ox,oy in ti.static(ti.ndrange(3,3)):
                gx=base_x+ox
                gy=base_y+oy
                if 0<=gx<GRID_LEN and 0<=gy<GRID_HEI:
                    idx=gy*GRID_LEN+gx
                    if grid_mass[idx]>0.0:
                        r=particle_pos[i]-grid_pos[idx]
                        weight=kernel_func(r[0]/GRID_SIZE)*kernel_func(r[1]/GRID_SIZE)
                        grid_vel[idx][1]+=weight*impulse_y/grid_mass[idx]
                        grid_vel[idx][0]+=weight*impulse_x/grid_mass[idx]
        
@ti.kernel
def G2P():
    for i in range(NUM_PARTICLES):
        old_v=particle_vel[i]
        pic_v=ti.Vector([0.0,0.0])
        flip_v=old_v
        particle_vel[i]=ti.Vector([0.0,0.0])
        particle_dvel[i]=ti.Matrix([[0.0,0.0],[0.0,0.0]])
        base_x=int(particle_pos[i][0]/GRID_SIZE-0.5)
        base_y=int(particle_pos[i][1]/GRID_SIZE-0.5)
        for ox,oy in ti.static(ti.ndrange(3,3)):
            gx=base_x+ox
            gy=base_y+oy
            if 0<=gx<GRID_LEN and 0<=gy<GRID_HEI:
                idx=gy*GRID_LEN+gx
                r=particle_pos[i]-grid_pos[idx]
                weight=kernel_func(r[0]/GRID_SIZE)*kernel_func(r[1]/GRID_SIZE)
                dN=ti.Vector([dkernel_func(r[0]/GRID_SIZE)*kernel_func(r[1]/GRID_SIZE),
                              dkernel_func(r[1]/GRID_SIZE)*kernel_func(r[0]/GRID_SIZE)])/GRID_SIZE
                pic_v+=weight*grid_vel[idx]
                flip_v+=weight*(grid_vel[idx]-grid_vel_old[idx])
                particle_dvel[i]+=grid_vel[idx].outer_product(dN)
        particle_vel[i]=(1.0-FLIP_RATIO)*pic_v+FLIP_RATIO*flip_v

def substep(dt):
    P2G()
    save_grid_vel()
    apply_particle_ground_contact(dt)
    update_grid_vel(dt)
    G2P()
    update_pos(dt)

def main():
    init()
    gui=ti.GUI("MPM",res=(800,800),background_color=0x112F41)
    DeltaT[None]=0.01
    while gui.running:
        for _ in range(SUBSTEPS):
            substep(DeltaT[None]/SUBSTEPS)
        gui.line(begin=(0.0,GROUND/(GRID_HEI*GRID_SIZE)),end=(1.0,GROUND/(GRID_HEI*GRID_SIZE)),radius=2,color=0xFFFFFF)
        gui.circles(particle_pos.to_numpy()/(GRID_HEI*GRID_SIZE),radius=2,color=0x66CCFF)
        gui.show()

if __name__=="__main__":
    main()
