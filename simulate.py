import taichi as ti

NUM_PARTICLES=40000

GRID_LEN=100
GRID_HEI=100
GRID_SIZE=0.01
NUM_GRIDS=10000

dt=ti.field(dtype=ti.f32,shape=())
particle_vel=ti.Vector.field(2,dtype=ti.f32,shape=NUM_PARTICLES)
particle_pos=ti.Vector.field(2,dtype=ti.f32,shape=NUM_PARTICLES)
particle_old_vel=ti.Vector.field(2,dtype=ti.f32,shape=NUM_PARTICLES)
grid_idx=ti.field(dtype=ti.i32,shape=NUM_PARTICLES)
grid_rho=ti.field(dtype=ti.f32,shape=NUM_GRIDS)
grid_velx=ti.field(dtype=ti.f32,shape=NUM_GRIDS)
grid_vely=ti.field(dtype=ti.f32,shape=NUM_GRIDS)
grid_weightx=ti.field(dtype=ti.f32,shape=NUM_GRIDS)
grid_weighty=ti.field(dtype=ti.f32,shape=NUM_GRIDS)
grid_pos=ti.field(dtype=ti.f32,shape=NUM_GRIDS)
grid_pressure=ti.field(dtype=ti.f32,shape=NUM_GRIDS)
grid_weight=ti.field(dtype=ti.f32,shape=NUM_GRIDS)

@ti.func
def kernel_func(r):
    r=abs(r)
    ret=0
    if r<0.5:
        ret=0.75-r*r
    elif r<1.5:
        ret=0.5*(1.5-r)*(1.5-r)
    return ret

@ti.kernel
def update_pos():
    for i in range(NUM_PARTICLES):
        particle_pos[i]+=particle_vel[i]*dt
        if particle_pos[i][0]<0:
            particle_pos[i][0]+=1.0
        if particle_pos[i][0]>1.0:
            particle_pos[i][0]-=1.0
        if particle_pos[i][1]<0:
            particle_pos[i][1]+=1.0
        if particle_pos[i][1]>1.0:
            particle_pos[i][1]-=1.0
        grid_idx[i]=int(particle_pos[i][1]/GRID_SIZE)*GRID_LEN+\
                    int(particle_pos[i][0]/GRID_SIZE)

@ti.kernel
def P2G():
    for i in range(NUM_GRIDS):
        grid_velx[i]=0.0
        grid_vely[i]=0.0
    for i in range(NUM_PARTICLES):
        ix,iy=grid_idx[i]%GRID_LEN,grid_idx[i]//GRID_LEN
        for ox,oy in ti.ndrange((-1,2),(-1,2)):
            nx=(ix+ox+GRID_LEN)%GRID_LEN
            ny=(iy+oy+GRID_HEI)%GRID_HEI
            idx=nx+ny*GRID_LEN
            r1=(grid_pos[idx]+ti.Vector([0.5*GRID_SIZE,0.0]))/GRID_SIZE
            r2=(grid_pos[idx]+ti.Vector([0.0,0.5*GRID_SIZE]))/GRID_SIZE
            grid_velx[idx]+=kernel_func(r1[0])*kernel_func(r1[1])*particle_vel[i][0]
            grid_vely[idx]+=kernel_func(r2[0])*kernel_func(r2[1])*particle_vel[i][1]
            grid_weightx[idx]+=kernel_func(r1[0])*kernel_func(r1[1])
            grid_weighty[idx]+=kernel_func(r2[0])*kernel_func(r2[1])
    for i in range(NUM_GRIDS):
        grid_velx[i]/=grid_weightx[i]
        grid_vely[i]/=grid_weighty[i]