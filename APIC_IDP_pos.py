import taichi as ti
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from PIL import Image

ti.init(arch=ti.cpu)

NUM_PARTICLES=40000
GRID_LEN=100
GRID_HEI=100
GRID_SIZE=1.0/GRID_LEN
NUM_GRIDS=GRID_LEN*GRID_HEI
PARTICLES_PER_CELL=NUM_PARTICLES//NUM_GRIDS
RHO0=1.0
MASS=RHO0*GRID_SIZE*GRID_SIZE/PARTICLES_PER_CELL
BETA=0.2
U0=1.0
DT=0.1
MU=0.001
SUBSTEP=10
IDP_ITER=1
LIC_RES=800
LIC_STEPS=10
LIC_STEP=1.0/LIC_RES
PI=3.141592653589793

amp=ti.field(dtype=ti.f32,shape=())
residual=ti.field(dtype=ti.f32,shape=())
rho_avg=ti.field(dtype=ti.f32,shape=())
grid_rho_L2=ti.field(dtype=ti.f32,shape=())
particle_vel=ti.Vector.field(2,dtype=ti.f32,shape=NUM_PARTICLES)
particle_C=ti.Matrix.field(2,2,dtype=ti.f32,shape=NUM_PARTICLES)
particle_exact_vel=ti.Vector.field(2,dtype=ti.f32,shape=NUM_PARTICLES)
particle_pos=ti.Vector.field(2,dtype=ti.f32,shape=NUM_PARTICLES)
particle_vel_old=ti.Vector.field(2,dtype=ti.f32,shape=NUM_PARTICLES)
grid_idx=ti.field(dtype=ti.i32,shape=NUM_PARTICLES)
grid_rho=ti.field(dtype=ti.f32,shape=NUM_GRIDS)
grid_velx=ti.field(dtype=ti.f32,shape=NUM_GRIDS)
grid_vely=ti.field(dtype=ti.f32,shape=NUM_GRIDS)
grid_velx_old=ti.field(dtype=ti.f32,shape=NUM_GRIDS)
grid_vely_old=ti.field(dtype=ti.f32,shape=NUM_GRIDS)
grid_weightx=ti.field(dtype=ti.f32,shape=NUM_GRIDS)
grid_weighty=ti.field(dtype=ti.f32,shape=NUM_GRIDS)
grid_pos=ti.Vector.field(2,dtype=ti.f32,shape=NUM_GRIDS)
grid_pressure=ti.field(dtype=ti.f32,shape=NUM_GRIDS)
grid_phi_grad=ti.Vector.field(2,dtype=ti.f32,shape=NUM_GRIDS)
grid_div_v=ti.field(dtype=ti.f32,shape=NUM_GRIDS)
lic_noise=ti.field(dtype=ti.f32,shape=(LIC_RES,LIC_RES))
lic_image=ti.Vector.field(3,dtype=ti.f32,shape=(LIC_RES,LIC_RES))
L2=ti.field(dtype=ti.f32,shape=())

@ti.func
def kernel_func(r):
    r=abs(r)
    ret=0.0
    if r<0.5:
        ret=0.75-r*r
    elif r<1.5:
        ret=0.5*(1.5-r)*(1.5-r)
    return ret

@ti.func
def periodic_diff(a,b):
    d=a-b
    if d[0]>0.5:
        d[0]-=1.0
    if d[0]<-0.5:
        d[0]+=1.0
    if d[1]>0.5:
        d[1]-=1.0
    if d[1]<-0.5:
        d[1]+=1.0
    return d

@ti.func
def wrap_pos(p):
    ret=p
    if ret[0]<0.0:
        ret[0]+=1.0
    if ret[0]>=1.0:
        ret[0]-=1.0
    if ret[1]<0.0:
        ret[1]+=1.0
    if ret[1]>=1.0:
        ret[1]-=1.0
    return ret

@ti.func
def grid_id(x,y):
    return ((y+GRID_HEI)%GRID_HEI)*GRID_LEN+(x+GRID_LEN)%GRID_LEN

@ti.func
def velocity_exact(p):
    x=2.0*PI*p[0]
    y=2.0*PI*p[1]
    return U0*ti.Vector([ti.sin(x)*ti.cos(y),-ti.cos(x)*ti.sin(y)])

@ti.func
def velocity_grad_exact(p):
    x=2.0*PI*p[0]
    y=2.0*PI*p[1]
    return U0*2.0*PI*ti.Matrix([[ti.cos(x)*ti.cos(y),-ti.sin(x)*ti.sin(y)],[ti.sin(x)*ti.sin(y),-ti.cos(x)*ti.cos(y)]])

@ti.func
def pressure_exact(p):
    x=2.0*PI*p[0]
    y=2.0*PI*p[1]
    return -RHO0*U0*U0*0.25*(ti.cos(2.0*x)+ti.cos(2.0*y))

@ti.kernel
def init():
    rho_avg[None]=RHO0
    for y,x in ti.ndrange(GRID_HEI,GRID_LEN):
        idx=x+y*GRID_LEN
        p=ti.Vector([(x+0.5)*GRID_SIZE,(y+0.5)*GRID_SIZE])
        grid_pos[idx]=p
        grid_pressure[idx]=pressure_exact(p)
        grid_rho[idx]=RHO0
        grid_velx[idx]=velocity_exact(p+ti.Vector([0.5*GRID_SIZE,0.0]))[0]
        grid_vely[idx]=velocity_exact(p+ti.Vector([0.0,0.5*GRID_SIZE]))[1]
        grid_velx_old[idx]=grid_velx[idx]
        grid_vely_old[idx]=grid_vely[idx]
    for i,j in ti.ndrange(LIC_RES,LIC_RES):
        lic_noise[i,j]=ti.random(ti.f32)
        lic_image[i,j]=ti.Vector([0.0,0.0,0.0])
    for i in range(NUM_PARTICLES):
        cell=i//PARTICLES_PER_CELL
        sub=i%PARTICLES_PER_CELL
        cx=cell%GRID_LEN
        cy=cell//GRID_LEN
        sx=sub%2
        sy=sub//2
        p=ti.Vector([(cx+(sx+0.5)*0.5)*GRID_SIZE,(cy+(sy+0.5)*0.5)*GRID_SIZE])
        particle_pos[i]=p
        particle_vel[i]=velocity_exact(p)
        particle_C[i]=velocity_grad_exact(p)
        particle_vel_old[i]=particle_vel[i]
        grid_idx[i]=cy*GRID_LEN+cx

@ti.kernel
def update_pos(dt:ti.f32):
    for i in range(NUM_PARTICLES):
        p=wrap_pos(particle_pos[i]+particle_vel[i]*dt)
        particle_pos[i]=p
        ix=int(p[0]/GRID_SIZE)%GRID_LEN
        iy=int(p[1]/GRID_SIZE)%GRID_HEI
        grid_idx[i]=iy*GRID_LEN+ix

@ti.kernel
def P2G():
    rho_avg[None]=0.0
    rho_l2=0.0
    for i in range(NUM_GRIDS):
        grid_velx[i]=0.0
        grid_vely[i]=0.0
        grid_weightx[i]=0.0
        grid_weighty[i]=0.0
        grid_rho[i]=0.0
    for i in range(NUM_PARTICLES):
        ix,iy=grid_idx[i]%GRID_LEN,grid_idx[i]//GRID_LEN
        for ox,oy in ti.ndrange((-2,3),(-2,3)):
            nx=(ix+ox+GRID_LEN)%GRID_LEN
            ny=(iy+oy+GRID_HEI)%GRID_HEI
            idx=nx+ny*GRID_LEN
            r=periodic_diff(grid_pos[idx],particle_pos[i])/GRID_SIZE
            r1=periodic_diff(grid_pos[idx]+ti.Vector([0.5*GRID_SIZE,0.0]),particle_pos[i])/GRID_SIZE
            r2=periodic_diff(grid_pos[idx]+ti.Vector([0.0,0.5*GRID_SIZE]),particle_pos[i])/GRID_SIZE
            w=kernel_func(r[0])*kernel_func(r[1])
            w1=kernel_func(r1[0])*kernel_func(r1[1])
            w2=kernel_func(r2[0])*kernel_func(r2[1])
            affine1=particle_vel[i]+particle_C[i]@periodic_diff(grid_pos[idx]+ti.Vector([0.5*GRID_SIZE,0.0]),particle_pos[i])
            affine2=particle_vel[i]+particle_C[i]@periodic_diff(grid_pos[idx]+ti.Vector([0.0,0.5*GRID_SIZE]),particle_pos[i])
            grid_velx[idx]+=w1*affine1[0]
            grid_vely[idx]+=w2*affine2[1]
            grid_weightx[idx]+=w1
            grid_weighty[idx]+=w2
            grid_rho[idx]+=MASS*w/(GRID_SIZE*GRID_SIZE)
    for i in range(NUM_GRIDS):
        rho_avg[None]+=grid_rho[i]
        rho_l2+=(grid_rho[i]-RHO0)**2
        if grid_weightx[i]>0.0:
            grid_velx[i]/=grid_weightx[i]
        if grid_weighty[i]>0.0:
            grid_vely[i]/=grid_weighty[i]
        grid_velx_old[i]=grid_velx[i]
        grid_vely_old[i]=grid_vely[i]
    rho_avg[None]/=NUM_GRIDS
    grid_rho_L2[None]=ti.sqrt(rho_l2/(NUM_GRIDS*RHO0*RHO0))
    for i in range(NUM_GRIDS):
        x=i%GRID_LEN
        y=i//GRID_LEN
        left=grid_id(x-1,y)
        down=grid_id(x,y-1)
        grid_div_v[i]=(grid_velx[i]-grid_velx[left]+grid_vely[i]-grid_vely[down])/GRID_SIZE

@ti.kernel
def apply_viscosity(dt:ti.f32):
    rho0=ti.max(rho_avg[None],1e-6)
    nu=MU/rho0
    inv_h2=1.0/(GRID_SIZE*GRID_SIZE)
    for i in range(NUM_GRIDS):
        x=i%GRID_LEN
        y=i//GRID_LEN
        left=grid_id(x-1,y)
        right=grid_id(x+1,y)
        down=grid_id(x,y-1)
        up=grid_id(x,y+1)
        lapx=(grid_velx_old[left]+grid_velx_old[right]+grid_velx_old[down]+grid_velx_old[up]-4.0*grid_velx_old[i])*inv_h2
        lapy=(grid_vely_old[left]+grid_vely_old[right]+grid_vely_old[down]+grid_vely_old[up]-4.0*grid_vely_old[i])*inv_h2
        grid_velx[i]=grid_velx_old[i]+dt*nu*lapx
        grid_vely[i]=grid_vely_old[i]+dt*nu*lapy
    for i in range(NUM_GRIDS):
        x=i%GRID_LEN
        y=i//GRID_LEN
        left=grid_id(x-1,y)
        down=grid_id(x,y-1)
        grid_div_v[i]=(grid_velx[i]-grid_velx[left]+grid_vely[i]-grid_vely[down])/GRID_SIZE

def solve_pressure(dt):
    div_v=grid_div_v.to_numpy()
    rho0=float(rho_avg[None])
    rows=[]
    cols=[]
    data=[]
    b=np.zeros(NUM_GRIDS,dtype=np.float32)
    for i in range(NUM_GRIDS-1):
        x=i%GRID_LEN
        y=i//GRID_LEN
        left=y*GRID_LEN+(x-1+GRID_LEN)%GRID_LEN
        right=y*GRID_LEN+(x+1)%GRID_LEN
        down=((y-1+GRID_HEI)%GRID_HEI)*GRID_LEN+x
        up=((y+1)%GRID_HEI)*GRID_LEN+x
        rows+=[i,i,i,i,i]
        cols+=[i,left,right,down,up]
        data+=[-4.0,1.0,1.0,1.0,1.0]
        b[i]=GRID_SIZE*GRID_SIZE*rho0*div_v[i]/dt
    rows.append(NUM_GRIDS-1)
    cols.append(NUM_GRIDS-1)
    data.append(1.0)
    b[NUM_GRIDS-1]=0.0
    A=coo_matrix((data,(rows,cols)),shape=(NUM_GRIDS,NUM_GRIDS)).tocsr()
    pressure=spsolve(A,b).astype(np.float32)
    grid_pressure.from_numpy(pressure)

def solve_position_pressure():
    rho=grid_rho.to_numpy()
    rho0=float(rho_avg[None])
    rows=[]
    cols=[]
    data=[]
    b=np.zeros(NUM_GRIDS,dtype=np.float32)
    for i in range(NUM_GRIDS-1):
        x=i%GRID_LEN
        y=i//GRID_LEN
        left=y*GRID_LEN+(x-1+GRID_LEN)%GRID_LEN
        right=y*GRID_LEN+(x+1)%GRID_LEN
        down=((y-1+GRID_HEI)%GRID_HEI)*GRID_LEN+x
        up=((y+1)%GRID_HEI)*GRID_LEN+x
        rows+=[i,i,i,i,i]
        cols+=[i,left,right,down,up]
        data+=[-4.0,1.0,1.0,1.0,1.0]
        b[i]=GRID_SIZE*GRID_SIZE*(rho[i]-rho0)
    rows.append(NUM_GRIDS-1)
    cols.append(NUM_GRIDS-1)
    data.append(1.0)
    b[NUM_GRIDS-1]=0.0
    A=coo_matrix((data,(rows,cols)),shape=(NUM_GRIDS,NUM_GRIDS)).tocsr()
    pressure=spsolve(A,b).astype(np.float32)
    grid_pressure.from_numpy(pressure)

@ti.kernel
def update_grid_velocity(dt:ti.f32):
    rho0=ti.max(rho_avg[None],1e-6)
    for i in range(NUM_GRIDS):
        x=i%GRID_LEN
        y=i//GRID_LEN
        right=grid_id(x+1,y)
        up=grid_id(x,y+1)
        grid_velx[i]-=dt*(grid_pressure[right]-grid_pressure[i])/(rho0*GRID_SIZE)
        grid_vely[i]-=dt*(grid_pressure[up]-grid_pressure[i])/(rho0*GRID_SIZE)

@ti.kernel
def G2P(dt:ti.f32):
    for i in range(NUM_PARTICLES):
        ix,iy=grid_idx[i]%GRID_LEN,grid_idx[i]//GRID_LEN
        wx_sum=0.0
        wy_sum=0.0
        new_vel=ti.Vector([0.0,0.0])
        new_C=ti.Matrix([[0.0,0.0],[0.0,0.0]])
        for ox,oy in ti.ndrange((-2,3),(-2,3)):
            nx=(ix+ox+GRID_LEN)%GRID_LEN
            ny=(iy+oy+GRID_HEI)%GRID_HEI
            idx=nx+ny*GRID_LEN
            dx1=periodic_diff(grid_pos[idx]+ti.Vector([0.5*GRID_SIZE,0.0]),particle_pos[i])
            dx2=periodic_diff(grid_pos[idx]+ti.Vector([0.0,0.5*GRID_SIZE]),particle_pos[i])
            r1=dx1/GRID_SIZE
            r2=dx2/GRID_SIZE
            w1=kernel_func(r1[0])*kernel_func(r1[1])
            w2=kernel_func(r2[0])*kernel_func(r2[1])
            new_vel[0]+=w1*grid_velx[idx]
            new_vel[1]+=w2*grid_vely[idx]
            new_C[0,0]+=w1*grid_velx[idx]*dx1[0]
            new_C[0,1]+=w1*grid_velx[idx]*dx1[1]
            new_C[1,0]+=w2*grid_vely[idx]*dx2[0]
            new_C[1,1]+=w2*grid_vely[idx]*dx2[1]
            wx_sum+=w1
            wy_sum+=w2
        old_vel=particle_vel[i]
        if wx_sum>0.0:
            new_vel[0]/=wx_sum
        else:
            new_vel[0]=old_vel[0]
        if wy_sum>0.0:
            new_vel[1]/=wy_sum
        else:
            new_vel[1]=old_vel[1]
        particle_vel_old[i]=old_vel
        particle_vel[i]=new_vel
        particle_C[i]=new_C*(4.0/(GRID_SIZE*GRID_SIZE))

@ti.func
def sample_noise(p):
    q=wrap_pos(p)
    x=q[0]*LIC_RES-0.5
    y=q[1]*LIC_RES-0.5
    ix=ti.floor(x,ti.i32)
    iy=ti.floor(y,ti.i32)
    fx=x-ix
    fy=y-iy
    i0=(ix+LIC_RES)%LIC_RES
    j0=(iy+LIC_RES)%LIC_RES
    i1=(ix+1+LIC_RES)%LIC_RES
    j1=(iy+1+LIC_RES)%LIC_RES
    a=lic_noise[i0,j0]*(1.0-fx)+lic_noise[i1,j0]*fx
    b=lic_noise[i0,j1]*(1.0-fx)+lic_noise[i1,j1]*fx
    return a*(1.0-fy)+b*fy

@ti.func
def sample_scalar(f:ti.template(),p):
    q=wrap_pos(p)
    x=q[0]*GRID_LEN-0.5
    y=q[1]*GRID_HEI-0.5
    ix=ti.floor(x,ti.i32)
    iy=ti.floor(y,ti.i32)
    fx=x-ix
    fy=y-iy
    i00=grid_id(ix,iy)
    i10=grid_id(ix+1,iy)
    i01=grid_id(ix,iy+1)
    i11=grid_id(ix+1,iy+1)
    a=f[i00]*(1.0-fx)+f[i10]*fx
    b=f[i01]*(1.0-fx)+f[i11]*fx
    return a*(1.0-fy)+b*fy

@ti.func
def sample_velocity(p):
    return ti.Vector([sample_scalar(grid_velx,p),sample_scalar(grid_vely,p)])

@ti.kernel
def compute_position_gradient():
    for i in range(NUM_GRIDS):
        x=i%GRID_LEN
        y=i//GRID_LEN
        left=grid_id(x-1,y)
        right=grid_id(x+1,y)
        down=grid_id(x,y-1)
        up=grid_id(x,y+1)
        grid_phi_grad[i]=ti.Vector([
            (grid_pressure[right]-grid_pressure[left])/(2.0*GRID_SIZE),
            (grid_pressure[up]-grid_pressure[down])/(2.0*GRID_SIZE)
        ])

@ti.kernel
def correct_particle_positions(beta:ti.f32):
    rho0=ti.max(rho_avg[None],1e-6)
    for i in range(NUM_PARTICLES):
        p=particle_pos[i]
        ix,iy=grid_idx[i]%GRID_LEN,grid_idx[i]//GRID_LEN
        grad=ti.Vector([0.0,0.0])
        weight=0.0
        for ox,oy in ti.ndrange((-2,3),(-2,3)):
            nx=(ix+ox+GRID_LEN)%GRID_LEN
            ny=(iy+oy+GRID_HEI)%GRID_HEI
            idx=nx+ny*GRID_LEN
            r=periodic_diff(grid_pos[idx],p)/GRID_SIZE
            w=kernel_func(r[0])*kernel_func(r[1])
            grad+=w*grid_phi_grad[idx]
            weight+=w
        if weight>0.0:
            grad/=weight
        p=wrap_pos(p+beta*grad/rho0)
        particle_pos[i]=p
        ix=int(p[0]/GRID_SIZE)%GRID_LEN
        iy=int(p[1]/GRID_SIZE)%GRID_HEI
        grid_idx[i]=iy*GRID_LEN+ix

@ti.kernel
def render_lic():
    for i,j in ti.ndrange(LIC_RES,LIC_RES):
        base=ti.Vector([(i+0.5)/LIC_RES,(j+0.5)/LIC_RES])
        acc=sample_noise(base)
        cnt=1.0
        for d in ti.static(range(2)):
            sign=1.0
            if d==0:
                sign=-1.0
            p=base
            for _ in range(LIC_STEPS):
                v=sample_velocity(p)
                n=v.norm()
                if n>1e-6:
                    p=wrap_pos(p+sign*LIC_STEP*v/n)
                    acc+=sample_noise(p)
                    cnt+=1.0
        c=acc/cnt
        lic_image[i,j]=ti.Vector([c,c,c])

def load_noise_texture(path='noise.png'):
    img=Image.open(path).convert('F')
    if img.size!=(LIC_RES,LIC_RES):
        resample=getattr(Image,'Resampling',Image).BILINEAR
        img=img.resize((LIC_RES,LIC_RES),resample)
    noise=np.asarray(img,dtype=np.float32)
    maxv=float(noise.max())
    minv=float(noise.min())
    if maxv>minv:
        noise=(noise-minv)/(maxv-minv)
    else:
        noise.fill(0.5)
    lic_noise.from_numpy(noise)

def update_pos_idp(dt):
    update_pos(dt)
    for _ in range(IDP_ITER):
        P2G()
        solve_position_pressure()
        compute_position_gradient()
        correct_particle_positions(BETA)
    P2G()

def simulation_substep(dt):
    P2G()
    apply_viscosity(dt)
    solve_pressure(dt)
    update_grid_velocity(dt)
    G2P(dt)

@ti.kernel
def calculate_err(time:ti.f32):
    err_num=0.0
    err_den=0.0
    amp_num=0.0
    amp_den=0.0
    residual_num=0.0
    decay=ti.exp(-2.0*4*PI*PI*MU/RHO0*time)
    for i in range(NUM_PARTICLES):
        phi=velocity_exact(particle_pos[i])
        v0=phi*decay
        v1=particle_vel[i]
        particle_exact_vel[i]=v0
        diff=v1-v0
        err_num+=diff.dot(diff)
        err_den+=v0.dot(v0)
        amp_num+=v1.dot(phi)
        amp_den+=phi.dot(phi)
    L2[None]=ti.sqrt(err_num/ti.max(err_den,1e-12))
    amp[None]=amp_num/ti.max(amp_den,1e-12)
    for i in range(NUM_PARTICLES):
        phi=velocity_exact(particle_pos[i])
        diff=particle_vel[i]-amp[None]*phi
        residual_num+=diff.dot(diff)
    residual[None]=ti.sqrt(residual_num/ti.max(amp[None]*amp[None]*amp_den,1e-12))

def draw_LIC():
    init()
    load_noise_texture()
    gui=ti.GUI('APIC_IDP_pos_LIC',(LIC_RES,LIC_RES))
    frame=0
    while gui.running:
        for _ in range(SUBSTEP):
            simulation_substep(DT/SUBSTEP)
            update_pos_idp(DT/SUBSTEP)
        render_lic()
        gui.set_image(lic_image)
        gui.text(f'frame {frame}',pos=(0.02,0.96),color=0xFFFFFF)
        gui.show()
        frame+=1


def draw_particle():
    init()
    gui=ti.GUI('APIC_IDP_pos_particles',(LIC_RES,LIC_RES))
    frame=0
    while gui.running:
        for _ in range(SUBSTEP):
            simulation_substep(DT/SUBSTEP)
            update_pos_idp(DT/SUBSTEP)
        gui.clear(0x000000)
        gui.circles(particle_pos.to_numpy(),radius=1,color=0x66CCFF)
        gui.text(f'frame {frame}',pos=(0.02,0.96),color=0xFFFFFF)
        gui.show()
        frame+=1
        
def main():
    init()
    frame=0
    with open(f"data/APIC_IDP_pos.csv",'w') as f:
        f.write("time,vel_L2,rho_avg,rho_L2,amp,residual\n")
        while frame<100:
            for _ in range(SUBSTEP-1):
                simulation_substep(DT/SUBSTEP)
                update_pos_idp(DT/SUBSTEP)
            frame+=1
            simulation_substep(DT/SUBSTEP)
            calculate_err(float(frame)*DT)
            update_pos_idp(DT/SUBSTEP)
            print(f"{float(frame)*DT} {L2[None]} {rho_avg[None]} {grid_rho_L2[None]} {amp[None]} {residual[None]}")
            f.write(f"{float(frame)*DT},{L2[None]},{rho_avg[None]},{grid_rho_L2[None]},{amp[None]},{residual[None]}\n")

if __name__=='__main__':
    main()
