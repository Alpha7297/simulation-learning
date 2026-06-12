import numpy as np
import taichi as ti
from scipy.sparse import coo_matrix,csr_matrix,diags,lil_matrix
from scipy.sparse.linalg import cg,spsolve,bicgstab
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
GRID_NUM=GRID_HEI*GRID_WID
PRESSURE_MAX_NNZ=GRID_NUM*5
FLIP_RATIO=0.95
MAX_NUM_PARTICLES=5000
ETA=1e-5
EPS=1e-8
H=GRID_SIZE
BETA=0.1
AIR_RATIO=0.5
FRAME_DT=1.0/60.0
MAX_SPEED=1000.0
RESTITUTION=0.2
COLLISION_EPS=1e-3

dt=ti.field(dtype=ti.f32,shape=())
grid_idx=ti.Vector.field(2, dtype=ti.i32, shape=MAX_NUM_PARTICLES)
f_ext=ti.Vector.field(2,dtype=ti.f32,shape=())
grid_rho=ti.field(dtype=ti.f32,shape=GRID_NUM)
#行优先存储
grid_center_pos=ti.Vector.field(2,dtype=ti.f32,shape=GRID_NUM)
grid_cnt=ti.field(dtype=ti.i32,shape=GRID_NUM)
horizontal_pos=ti.Vector.field(2,dtype=ti.f32,shape=GRID_NUM)
vertical_pos=ti.Vector.field(2,dtype=ti.f32,shape=GRID_NUM)
horizontal_last_vel=ti.field(dtype=ti.f32,shape=GRID_NUM)
vertical_last_vel=ti.field(dtype=ti.f32,shape=GRID_NUM)
horizontal_vel=ti.field(dtype=ti.f32,shape=GRID_NUM)
vertical_vel=ti.field(dtype=ti.f32,shape=GRID_NUM)
horizontal_grid_cnt=ti.field(dtype=ti.f32,shape=GRID_NUM)
vertical_grid_cnt=ti.field(dtype=ti.f32,shape=GRID_NUM)
#0,1,2表示liquid air solid
grid_type=ti.field(dtype=ti.i32,shape=GRID_NUM)
particle_pos=ti.Vector.field(2, dtype=ti.f32, shape=MAX_NUM_PARTICLES)
particle_old_vel=ti.Vector.field(2,dtype=ti.f32,shape=MAX_NUM_PARTICLES)
particle_vel=ti.Vector.field(2, dtype=ti.f32, shape=MAX_NUM_PARTICLES)
particle_valid=ti.field(dtype=ti.i32, shape=MAX_NUM_PARTICLES)
#求解压强部分
grid_pressure=ti.field(dtype=ti.f32,shape=GRID_NUM)
solver_pressure=ti.field(dtype=ti.f32,shape=GRID_NUM)
liquid_grid_idx=ti.field(dtype=ti.i32,shape=GRID_NUM)
liquid_solver_idx=ti.field(dtype=ti.i32,shape=GRID_NUM)
pressure_rows=ti.field(dtype=ti.i32,shape=PRESSURE_MAX_NNZ)
pressure_cols=ti.field(dtype=ti.i32,shape=PRESSURE_MAX_NNZ)
pressure_data=ti.field(dtype=ti.f32,shape=PRESSURE_MAX_NNZ)
pressure_b=ti.field(dtype=ti.f32,shape=GRID_NUM)
pressure_cnt=ti.field(dtype=ti.i32,shape=GRID_NUM)
pressure_liquid_cnt=ti.field(dtype=ti.i32,shape=())
pressure_nnz=ti.field(dtype=ti.i32,shape=())
pressure_rho_sum=ti.field(dtype=ti.f32,shape=())
rest_rho=ti.field(dtype=ti.f32,shape=())
dr=ti.Vector.field(2, dtype=ti.i32, shape=9)
particle_num=ti.field(dtype=ti.i32,shape=())

@ti.kernel
def init():
    for i in ti.static(range(3)):
        for j in ti.static(range(3)):
            dr[i*3+j]=ti.Vector([i-1,j-1])
    particle_num[None]=0
    f_ext[None]=ti.Vector([0.0,100.0])
    dt[None]=FRAME_DT
    for x in range(GRID_WID):
        for y in range(GRID_HEI):
            idx=x*GRID_HEI+y
            grid_center_pos[idx]=ti.Vector([(x+0.5)*GRID_SIZE,(y+0.5)*GRID_SIZE])
            horizontal_pos[idx]=ti.Vector([(x+1.0)*GRID_SIZE,(y+0.5)*GRID_SIZE])
            vertical_pos[idx]=ti.Vector([(x+0.5)*GRID_SIZE,(y+1.0)*GRID_SIZE])
            grid_pressure[idx]=0
            horizontal_vel[idx]=0
            vertical_vel[idx]=0
            horizontal_last_vel[idx]=0
            vertical_last_vel[idx]=0
            grid_cnt[idx]=0
            if x<WALL_THICKNESS or y<WALL_THICKNESS or x>=GRID_WID-WALL_THICKNESS or y>=GRID_HEI-WALL_THICKNESS:
                grid_type[idx]=2
            else:
                grid_type[idx]=1
    start_x=(GRID_WID-INIT_LIQUID_WID)//2
    start_y=(GRID_HEI-INIT_LIQUID_HEI)//2
    for x in range(INIT_LIQUID_WID):
        for y in range(INIT_LIQUID_HEI):
            cell_x=start_x+x
            cell_y=start_y+y
            idx=cell_x*GRID_HEI+cell_y
            if grid_type[idx]!=2:
                grid_type[idx]=0
                for px in ti.static(range(2)):
                    for py in ti.static(range(2)):
                        p=ti.atomic_add(particle_num[None],1)
                        if p<MAX_NUM_PARTICLES:
                            pos=ti.Vector([(cell_x+0.25+0.5*px)*GRID_SIZE,(cell_y+0.25+0.5*py)*GRID_SIZE])
                            particle_pos[p]=pos
                            particle_vel[p]=ti.Vector([0.0,0.0])
                            particle_old_vel[p]=ti.Vector([0.0,0.0])
                            particle_valid[p]=1
                            grid_idx[p]=ti.Vector([cell_x,cell_y])
    for i in range(particle_num[None],MAX_NUM_PARTICLES):
        particle_valid[i]=0
    for i in range(GRID_NUM):
        grid_rho[i]=0
        grid_cnt[i]=0
    for i in range(MAX_NUM_PARTICLES):
        if particle_valid[i]:
            ix=ti.cast(particle_pos[i][0]//GRID_SIZE,ti.i32)
            iy=ti.cast(particle_pos[i][1]//GRID_SIZE,ti.i32)
            if ix>=0 and iy>=0 and ix<GRID_WID and iy<GRID_HEI:
                idx=ix*GRID_HEI+iy
                if grid_type[idx]!=2:
                    for j in range(9):
                        nx=ix+dr[j][0]
                        ny=iy+dr[j][1]
                        if nx>=0 and ny>=0 and nx<GRID_WID and ny<GRID_HEI:
                            idxx=nx*GRID_HEI+ny
                            if grid_type[idxx]!=2:
                                r=(particle_pos[i]-grid_center_pos[idxx])/H
                                grid_rho[idxx]+=kernel_func(r[0])*kernel_func(r[1])
                                grid_cnt[idxx]+=1
    rho_sum=0.0
    rho_cnt=0.0
    for i in range(GRID_NUM):
        if grid_type[i]==0 and grid_rho[i]>EPS:
            rho_sum+=grid_rho[i]
            rho_cnt+=1.0
    rest_rho[None]=1.0
    if rho_cnt>0:
        rest_rho[None]=ti.max(rho_sum/rho_cnt,EPS)
    
@ti.func
def kernel_func(r):
    r=ti.abs(r)
    ret=0.0
    if r<0.5:
        ret=0.75-r*r
    elif r<1.5:
        ret=0.5*(1.5-r)**2
    return ret

@ti.func
def valid_horizontal_face(x:ti.i32,y:ti.i32):
    ret=0
    if x>=0 and x+1<GRID_WID and y>=0 and y<GRID_HEI:
        left=x*GRID_HEI+y
        right=(x+1)*GRID_HEI+y
        if grid_type[left]!=2 and grid_type[right]!=2:
            if grid_type[left]==0 or grid_type[right]==0:
                ret=1
    return ret

@ti.func
def valid_vertical_face(x:ti.i32,y:ti.i32):
    ret=0
    if x>=0 and x<GRID_WID and y>=0 and y+1<GRID_HEI:
        top=x*GRID_HEI+y
        bottom=x*GRID_HEI+y+1
        if grid_type[top]!=2 and grid_type[bottom]!=2:
            if grid_type[top]==0 or grid_type[bottom]==0:
                ret=1
    return ret

@ti.kernel
def P2G():
    for i in range(GRID_WID*GRID_HEI):
        horizontal_grid_cnt[i]=0
        vertical_grid_cnt[i]=0
        horizontal_vel[i]=0
        vertical_vel[i]=0
        grid_rho[i]=0
        grid_cnt[i]=0
        if grid_type[i]!=2:
            grid_type[i]=1

    for i in range(MAX_NUM_PARTICLES):
        if particle_valid[i]:
            ix=ti.cast(particle_pos[i][0]//GRID_SIZE,ti.i32)
            iy=ti.cast(particle_pos[i][1]//GRID_SIZE,ti.i32)
            if ix>=0 and iy>=0 and ix<GRID_WID and iy<GRID_HEI:
                idx=ix*GRID_HEI+iy
                if grid_type[idx]!=2:
                    grid_idx[i]=ti.Vector([ix,iy])
    for i in range(MAX_NUM_PARTICLES):
        if particle_valid[i]:
            ix=ti.cast(particle_pos[i][0]//GRID_SIZE,ti.i32)
            iy=ti.cast(particle_pos[i][1]//GRID_SIZE,ti.i32)
            if ix>=0 and iy>=0 and ix<GRID_WID and iy<GRID_HEI:
                idx=ix*GRID_HEI+iy
                if grid_type[idx]!=2:
                    for j in range(9):
                        nx=ix+dr[j][0]
                        ny=iy+dr[j][1]
                        if nx>=0 and ny>=0 and nx<GRID_WID and ny<GRID_HEI:
                            idxx=nx*GRID_HEI+ny
                            if grid_type[idxx]==2:
                                continue
                            r=(particle_pos[i]-grid_center_pos[idxx])/H
                            grid_rho[idxx]+=kernel_func(r[0])*kernel_func(r[1])
                            grid_cnt[idxx]+=1
    for i in range(GRID_NUM):
        if grid_type[i]!=2:
            if grid_rho[i]>AIR_RATIO*rest_rho[None]:
                grid_type[i]=0
    for i in range(MAX_NUM_PARTICLES):
        if particle_valid[i]:
            ix=ti.cast(particle_pos[i][0]//GRID_SIZE,ti.i32)
            iy=ti.cast(particle_pos[i][1]//GRID_SIZE,ti.i32)
            if ix>=0 and iy>=0 and ix<GRID_WID and iy<GRID_HEI:
                idx=ix*GRID_HEI+iy
                if grid_type[idx]!=2:
                    grid_type[idx]=0

    for i in range(MAX_NUM_PARTICLES):
        if particle_valid[i]==0:
            continue
        pos=particle_pos[i]
        base_x=ti.cast(ti.floor(pos[0]/H),ti.i32)-1
        base_y=ti.cast(ti.floor(pos[1]/H-0.5),ti.i32)
        for dx in ti.static(range(2)):
            for dy in ti.static(range(2)):
                cx=base_x+dx
                cy=base_y+dy
                if cx>=0 and cy>=0 and cx<GRID_WID and cy<GRID_HEI:
                    idx=cx*GRID_HEI+cy
                    if valid_horizontal_face(cx,cy)==1:
                        r=(pos-horizontal_pos[idx])/H
                        w=kernel_func(r[0])*kernel_func(r[1])
                        horizontal_vel[idx]+=w*particle_vel[i][0]
                        horizontal_grid_cnt[idx]+=w
        base_x=ti.cast(ti.floor(pos[0]/H-0.5),ti.i32)
        base_y=ti.cast(ti.floor(pos[1]/H),ti.i32)-1
        for dx in ti.static(range(2)):
            for dy in ti.static(range(2)):
                cx=base_x+dx
                cy=base_y+dy
                if cx>=0 and cy>=0 and cx<GRID_WID and cy<GRID_HEI:
                    idx=cx*GRID_HEI+cy
                    if valid_vertical_face(cx,cy)==1:
                        r=(pos-vertical_pos[idx])/H
                        w=kernel_func(r[0])*kernel_func(r[1])
                        vertical_vel[idx]+=w*particle_vel[i][1]
                        vertical_grid_cnt[idx]+=w
    
    for i in range(GRID_HEI*GRID_WID):
        x=i//GRID_HEI
        y=i%GRID_HEI
        if valid_horizontal_face(x,y)==1:
            if horizontal_grid_cnt[i]>EPS:
                horizontal_vel[i]/=horizontal_grid_cnt[i]
            horizontal_last_vel[i]=horizontal_vel[i]
        else:
            horizontal_last_vel[i]=0
        if valid_vertical_face(x,y)==1:
            if vertical_grid_cnt[i]>EPS:
                vertical_vel[i]/=vertical_grid_cnt[i]
            vertical_last_vel[i]=vertical_vel[i]
        else:
            vertical_last_vel[i]=0
        
@ti.kernel
def vel_without_pressure(dt:ti.f32):
    for i in range(GRID_HEI*GRID_WID):
        x=i//GRID_HEI
        y=i%GRID_HEI
        if valid_horizontal_face(x,y)==1:
            laplacex=(horizontal_vel[i]*2-horizontal_vel[i+GRID_HEI]-horizontal_vel[i-GRID_HEI])/(H*H)
            horizontal_vel[i]+=dt*(f_ext[None][0]+ETA*laplacex)
        if valid_vertical_face(x,y)==1:
            laplacey=(vertical_vel[i]*2-vertical_vel[i+1]-vertical_vel[i-1])/(H*H)
            vertical_vel[i]+=dt*(f_ext[None][1]+ETA*laplacey)

@ti.func
def add_pressure_entry(row,col,value):
    k=ti.atomic_add(pressure_nnz[None],1)
    pressure_rows[k]=row
    pressure_cols[k]=col
    pressure_data[k]=value

@ti.kernel
def build_pressure_system(dt:ti.f32):
    pressure_liquid_cnt[None]=0
    pressure_nnz[None]=0
    pressure_rho_sum[None]=0
    for i in range(GRID_NUM):
        liquid_solver_idx[i]=-1
        pressure_b[i]=0
        grid_pressure[i]=0
        solver_pressure[i]=0
    for i in range(GRID_NUM):
        if grid_type[i]==0:
            row=ti.atomic_add(pressure_liquid_cnt[None],1)
            liquid_solver_idx[i]=row
            liquid_grid_idx[row]=i
            ti.atomic_add(pressure_rho_sum[None],grid_rho[i])
    if pressure_liquid_cnt[None]>0:
        rho0=ti.max(rest_rho[None],EPS)
        for i in range(GRID_NUM):
            if grid_type[i]!=0:
                continue
            row=liquid_solver_idx[i]
            add_pressure_entry(row,row,4)
            if grid_type[i+1]==0:
                add_pressure_entry(row,liquid_solver_idx[i+1],-1)
            elif grid_type[i+1]==2:
                add_pressure_entry(row,row,-1)
                pressure_b[row]+=rho0/dt*H*vertical_vel[i]
            if grid_type[i-1]==0:
                add_pressure_entry(row,liquid_solver_idx[i-1],-1)
            elif grid_type[i-1]==2:
                add_pressure_entry(row,row,-1)
                pressure_b[row]-=rho0/dt*H*vertical_vel[i-1]
            if grid_type[i+GRID_HEI]==0:
                add_pressure_entry(row,liquid_solver_idx[i+GRID_HEI],-1)
            elif grid_type[i+GRID_HEI]==2:
                add_pressure_entry(row,row,-1)
                pressure_b[row]+=rho0/dt*H*horizontal_vel[i]
            if grid_type[i-GRID_HEI]==0:
                add_pressure_entry(row,liquid_solver_idx[i-GRID_HEI],-1)
            elif grid_type[i-GRID_HEI]==2:
                add_pressure_entry(row,row,-1)
                pressure_b[row]-=rho0/dt*H*horizontal_vel[i-GRID_HEI]
            div_flux=horizontal_vel[i]+vertical_vel[i]-horizontal_vel[i-GRID_HEI]-vertical_vel[i-1]
            if ti.abs(grid_rho[i]-rho0)/rho0<0.05 or grid_rho[i]>rho0:
                pressure_b[row]+=BETA*H*H*(grid_rho[i]-rho0)/(dt*dt)
            pressure_b[row]-=rho0*H/dt*div_flux

@ti.kernel
def write_pressure_back(dt:ti.f32):
    rho0=ti.max(rest_rho[None],EPS)
    for i in range(GRID_NUM):
        pressure_cnt[i]=0
        if grid_type[i]!=0:
            grid_pressure[i]=0
    for row in range(pressure_liquid_cnt[None]):
        idx=liquid_grid_idx[row]
        grid_pressure[idx]=solver_pressure[row]
    for x,y in ti.ndrange(GRID_WID,GRID_HEI):
        idx=x*GRID_HEI+y
        if grid_type[idx]==0:
            p=grid_pressure[idx]
            if y+1<GRID_HEI:
                nidx=idx+1
                if grid_type[nidx]==2:
                    ti.atomic_add(grid_pressure[nidx],p+rho0/dt*H*vertical_vel[idx])
                    ti.atomic_add(pressure_cnt[nidx],1)
            if y-1>=0:
                nidx=idx-1
                if grid_type[nidx]==2:
                    ti.atomic_add(grid_pressure[nidx],p-rho0/dt*H*vertical_vel[idx-1])
                    ti.atomic_add(pressure_cnt[nidx],1)
            if x+1<GRID_WID:
                nidx=idx+GRID_HEI
                if grid_type[nidx]==2:
                    ti.atomic_add(grid_pressure[nidx],p+rho0/dt*H*horizontal_vel[idx])
                    ti.atomic_add(pressure_cnt[nidx],1)
            if x-1>=0:
                nidx=idx-GRID_HEI
                if grid_type[nidx]==2:
                    ti.atomic_add(grid_pressure[nidx],p-rho0/dt*H*horizontal_vel[idx-GRID_HEI])
                    ti.atomic_add(pressure_cnt[nidx],1)
    for i in range(GRID_NUM):
        if grid_type[i]==2 and pressure_cnt[i]>0:
            grid_pressure[i]/=pressure_cnt[i]
        

def solve_pressure(dt_value):
    build_pressure_system(dt_value)
    liquid_cnt=pressure_liquid_cnt[None]
    nnz=pressure_nnz[None]
    if liquid_cnt==0:
        return np.zeros(0,dtype=np.float32)
    rows=pressure_rows.to_numpy()[:nnz]
    cols=pressure_cols.to_numpy()[:nnz]
    data=pressure_data.to_numpy()[:nnz]
    b=pressure_b.to_numpy()[:liquid_cnt]
    A=coo_matrix((data,(rows,cols)),shape=(liquid_cnt,liquid_cnt)).tocsr()
    pressure,info=cg(A,b,rtol=1e-6,maxiter=1000)
    if info!=0:
        pressure=spsolve(A,b)
    pressure_full=np.zeros(GRID_NUM,dtype=np.float32)
    pressure_full[:liquid_cnt]=pressure.astype(np.float32)
    solver_pressure.from_numpy(pressure_full)
    write_pressure_back(dt_value)
    return pressure

@ti.kernel
def G2P():
    for i in range(MAX_NUM_PARTICLES):
        weight_x=0.0
        weight_y=0.0
        PIC_weightvel=ti.Vector([0.0,0.0])
        FLIP_weightvel=ti.Vector([0.0,0.0])
        if particle_valid[i]:
            old_vel=particle_vel[i]
            pos=particle_pos[i]
            base_x=ti.cast(ti.floor(pos[0]/H),ti.i32)-1
            base_y=ti.cast(ti.floor(pos[1]/H-0.5),ti.i32)
            for dx in ti.static(range(2)):
                for dy in ti.static(range(2)):
                    cx=base_x+dx
                    cy=base_y+dy
                    if cx>=0 and cy>=0 and cx<GRID_WID and cy<GRID_HEI:
                        idx=cx*GRID_HEI+cy
                        if valid_horizontal_face(cx,cy)==1:
                            r=(horizontal_pos[idx]-pos)/H
                            wx=kernel_func(r[0])*kernel_func(r[1])
                            weight_x+=wx
                            PIC_weightvel[0]+=wx*horizontal_vel[idx]
                            FLIP_weightvel[0]+=wx*(horizontal_vel[idx]-horizontal_last_vel[idx])
            base_x=ti.cast(ti.floor(pos[0]/H-0.5),ti.i32)
            base_y=ti.cast(ti.floor(pos[1]/H),ti.i32)-1
            for dx in ti.static(range(2)):
                for dy in ti.static(range(2)):
                    cx=base_x+dx
                    cy=base_y+dy
                    if cx>=0 and cy>=0 and cx<GRID_WID and cy<GRID_HEI:
                        idx=cx*GRID_HEI+cy
                        if valid_vertical_face(cx,cy)==1:
                            r=(vertical_pos[idx]-pos)/H
                            wy=kernel_func(r[0])*kernel_func(r[1])
                            weight_y+=wy
                            PIC_weightvel[1]+=wy*vertical_vel[idx]
                            FLIP_weightvel[1]+=wy*(vertical_vel[idx]-vertical_last_vel[idx])
            PIC_vel=old_vel
            FLIP_vel=old_vel
            if weight_x>EPS:
                PIC_vel[0]=PIC_weightvel[0]/weight_x
                FLIP_vel[0]=old_vel[0]+FLIP_weightvel[0]/weight_x
            if weight_y>EPS:
                PIC_vel[1]=PIC_weightvel[1]/weight_y
                FLIP_vel[1]=old_vel[1]+FLIP_weightvel[1]/weight_y
            particle_old_vel[i]=old_vel
            particle_vel[i]=(1-FLIP_RATIO)*PIC_vel+FLIP_RATIO*FLIP_vel
            speed=particle_vel[i].norm()
            if speed>MAX_SPEED:
                particle_vel[i]=particle_vel[i]/speed*MAX_SPEED
@ti.kernel
def update_vel(dt:ti.f32):
    rho0=ti.max(rest_rho[None],EPS)
    for x,y in ti.ndrange(GRID_WID,GRID_HEI):
        idx=x*GRID_HEI+y
        if x+1>=GRID_WID:
            horizontal_vel[idx]=0
        else:
            left=idx
            right=idx+GRID_HEI
            if grid_type[left]==2 or grid_type[right]==2:
                horizontal_vel[idx]=0
            elif grid_type[left]==0 or grid_type[right]==0:
                pl=0.0
                pr=0.0
                if grid_type[left]==0:
                    pl=grid_pressure[left]
                if grid_type[right]==0:
                    pr=grid_pressure[right]
                horizontal_vel[idx]-=dt*(pr-pl)/(H*rho0)
            else:
                horizontal_vel[idx]=0
        if y+1>=GRID_HEI:
            vertical_vel[idx]=0
        else:
            top=idx
            bottom=idx+1
            if grid_type[top]==2 or grid_type[bottom]==2:
                vertical_vel[idx]=0
            elif grid_type[top]==0 or grid_type[bottom]==0:
                pt=0.0
                pb=0.0
                if grid_type[top]==0:
                    pt=grid_pressure[top]
                if grid_type[bottom]==0:
                    pb=grid_pressure[bottom]
                vertical_vel[idx]-=dt*(pb-pt)/(H*rho0)
            else:
                vertical_vel[idx]=0

@ti.kernel
def update_pos(dt:ti.f32):
    min_x=WALL_THICKNESS*GRID_SIZE+COLLISION_EPS
    max_x=(GRID_WID-WALL_THICKNESS)*GRID_SIZE-COLLISION_EPS
    min_y=WALL_THICKNESS*GRID_SIZE+COLLISION_EPS
    max_y=(GRID_HEI-WALL_THICKNESS)*GRID_SIZE-COLLISION_EPS
    for i in range(MAX_NUM_PARTICLES):
        if particle_valid[i]:
            pos=particle_pos[i]+particle_vel[i]*dt
            vel=particle_vel[i]
            if pos[0]<min_x:
                pos[0]=min_x
                if vel[0]<0:
                    vel[0]=-vel[0]*RESTITUTION
            if pos[0]>max_x:
                pos[0]=max_x
                if vel[0]>0:
                    vel[0]=-vel[0]*RESTITUTION
            if pos[1]<min_y:
                pos[1]=min_y
                if vel[1]<0:
                    vel[1]=-vel[1]*RESTITUTION
            if pos[1]>max_y:
                pos[1]=max_y
                if vel[1]>0:
                    vel[1]=-vel[1]*RESTITUTION
            particle_pos[i]=pos
            particle_vel[i]=vel
            ix=ti.cast(pos[0]//GRID_SIZE,ti.i32)
            iy=ti.cast(pos[1]//GRID_SIZE,ti.i32)
            ix=ti.min(ti.max(ix,WALL_THICKNESS),GRID_WID-WALL_THICKNESS-1)
            iy=ti.min(ti.max(iy,WALL_THICKNESS),GRID_HEI-WALL_THICKNESS-1)
            grid_idx[i]=ti.Vector([ix,iy])

def simulation_substep(dt_value):
    P2G()
    vel_without_pressure(dt_value)
    solve_pressure(dt_value)
    update_vel(dt_value)
    G2P()
    update_pos(dt_value)

def pressure_to_color(p,pmin,pmax):
    if pmax-pmin<EPS:
        return 0xFFFFFF
    t=(p-pmin)/(pmax-pmin)
    t=max(0.0,min(1.0,t))
    r=255
    g=int(255-115*t)
    b=int(255-255*t)
    return (r<<16)+(g<<8)+b

def world_to_screen(points):
    scale_x=1.0/(GRID_WID+2*PADDING)
    scale_y=1.0/(GRID_HEI+2*PADDING)
    out=np.empty_like(points,dtype=np.float32)
    out[:,0]=(points[:,0]/GRID_SIZE+PADDING)*scale_x
    out[:,1]=1.0-(points[:,1]/GRID_SIZE+PADDING)*scale_y
    return out

def render(gui):
    types=grid_type.to_numpy()
    pressure=grid_pressure.to_numpy()
    liquid_pressure=pressure[types==0]
    pmin=0.0
    pmax=max(float(liquid_pressure.max()),EPS) if liquid_pressure.size>0 else EPS
    air_color=0xFFFFFF
    wall_color=0x8B5A2B
    edge_color=0x000000
    grid_line_color=0xD8D8D8
    gui.clear(air_color)
    inv_w=1.0/(GRID_WID+2*PADDING)
    inv_h=1.0/(GRID_HEI+2*PADDING)
    for x in range(GRID_WID):
        for y in range(GRID_HEI):
            idx=x*GRID_HEI+y
            color=-1
            if types[idx]==2:
                color=wall_color
            elif types[idx]==0:
                color=pressure_to_color(float(pressure[idx]),pmin,pmax)
            if color>=0:
                x0=(x+PADDING)*inv_w
                x1=(x+1+PADDING)*inv_w
                y0=1.0-(y+1+PADDING)*inv_h
                y1=1.0-(y+PADDING)*inv_h
                a=np.array([[x0,y0]],dtype=np.float32)
                b=np.array([[x1,y0]],dtype=np.float32)
                c=np.array([[x1,y1]],dtype=np.float32)
                d=np.array([[x0,y1]],dtype=np.float32)
                gui.triangles(a,b,c,color=color)
                gui.triangles(a,c,d,color=color)
                if types[idx]==2:
                    pts=np.array([[x0,y0],[x1,y0],[x1,y1],[x0,y1]],dtype=np.float32)
                    gui.lines(pts,np.roll(pts,-1,axis=0),radius=1,color=edge_color)
    for x in range(GRID_WID+1):
        xcoord=(x+PADDING)*inv_w
        begin=np.array([[xcoord,1.0-PADDING*inv_h]],dtype=np.float32)
        end=np.array([[xcoord,1.0-(PADDING+GRID_HEI)*inv_h]],dtype=np.float32)
        gui.lines(begin,end,radius=1,color=grid_line_color)
    for y in range(GRID_HEI+1):
        ycoord=1.0-(y+PADDING)*inv_h
        begin=np.array([[PADDING*inv_w,ycoord]],dtype=np.float32)
        end=np.array([[(PADDING+GRID_WID)*inv_w,ycoord]],dtype=np.float32)
        gui.lines(begin,end,radius=1,color=grid_line_color)
    border=np.array([
        [PADDING*inv_w,1.0-PADDING*inv_h],
        [(PADDING+GRID_WID)*inv_w,1.0-PADDING*inv_h],
        [(PADDING+GRID_WID)*inv_w,1.0-(PADDING+GRID_HEI)*inv_h],
        [PADDING*inv_w,1.0-(PADDING+GRID_HEI)*inv_h],
    ],dtype=np.float32)
    gui.lines(border,np.roll(border,-1,axis=0),radius=2,color=edge_color)
    pos=particle_pos.to_numpy()[:particle_num[None]]
    valid=particle_valid.to_numpy()[:particle_num[None]]>0
    if np.any(valid):
        draw_pos=world_to_screen(pos[valid])
        gui.circles(draw_pos,radius=2,color=0x2F80ED)

if __name__=="__main__":
    init()
    gui=ti.GUI("PIC/FLIP",res=(SCREEN_W,SCREEN_H))
    while gui.running:
        sub_dt=dt[None]/SUBSTEPS
        for _ in range(SUBSTEPS):
            simulation_substep(sub_dt)
        render(gui)
        gui.show()
