#与task3类似，包含矩阵法和迭代法两套求解器，在355行和372行
import taichi as ti
ti.init(arch=ti.cpu)
import Mat
import Quat
from check_collide import check_collide_kernel,check_collide_func
import time
import numpy as np
MATRIX_EPSILON=1e-4
NUM_BLOCKS=25
BLOCK_RESTITUTION=0.9
BLOCK_FRICTION=0.1
GROUND_RESTITUTION=0.5
GROUND_FRICTION=0.5
MIN_BINARY_TIME=1e-5
FPS_LIMIT=60
MIN_COLLIDE_DIST=1e-2
GROUND_SOLVER_ITERS=5
MAX_CCD_ITERATION=10
GRAVITY=3.0
#基础类型
vec3=ti.types.vector(3,ti.f32)
vec4=ti.types.vector(4,ti.f32)
mat3=ti.types.matrix(3,3,ti.f32)
#基础参数
pos=ti.Vector.field(3,dtype=ti.f32,shape=NUM_BLOCKS)
size=ti.Vector.field(3,dtype=ti.f32,shape=NUM_BLOCKS)
quat=ti.Vector.field(4,dtype=ti.f32,shape=NUM_BLOCKS)
vertex_pos=ti.Vector.field(3,dtype=ti.f32,shape=(NUM_BLOCKS,8))
vertex_pos_flatten=ti.Vector.field(3,dtype=ti.f32,shape=(8*NUM_BLOCKS))
vel=ti.Vector.field(3,dtype=ti.f32,shape=NUM_BLOCKS)
omega=ti.Vector.field(3,dtype=ti.f32,shape=NUM_BLOCKS)
inertia=ti.Matrix.field(3,3,dtype=ti.f32,shape=NUM_BLOCKS)
mass=ti.field(dtype=ti.f32,shape=NUM_BLOCKS)
gravity=ti.Vector.field(3,dtype=ti.f32,shape=())

meshes=ti.field(dtype=ti.i32,shape=36*NUM_BLOCKS)
line=ti.field(dtype=ti.i32,shape=24*NUM_BLOCKS)

dt=ti.field(dtype=ti.f32,shape=())

#储存碰撞对
pair_collide_n=ti.Vector.field(3,dtype=ti.f32,shape=())
pair_witness_1=ti.Vector.field(3,dtype=ti.f32,shape=())
pair_witness_2=ti.Vector.field(3,dtype=ti.f32,shape=())

len_collide_pair=ti.field(dtype=ti.i32,shape=())
collide_pair=ti.Vector.field(2,dtype=ti.i32,shape=8*NUM_BLOCKS)

vertex_temp_1=ti.Vector.field(3,dtype=ti.f32,shape=8)
vertex_temp_2=ti.Vector.field(3,dtype=ti.f32,shape=8)

#储存地面参数
ground_vertex=ti.Vector.field(3,dtype=ti.f32,shape=8)
ground_mesh=ti.field(dtype=ti.i32,shape=36)
vertex_contact_ground=ti.field(dtype=ti.i32,shape=(NUM_BLOCKS,8))

#缓存
cache_pos=ti.Vector.field(3,dtype=ti.f32,shape=NUM_BLOCKS)
cache_quat=ti.Vector.field(4,dtype=ti.f32,shape=NUM_BLOCKS)
cache_vel=ti.Vector.field(3,dtype=ti.f32,shape=NUM_BLOCKS)
cache_omega=ti.Vector.field(3,dtype=ti.f32,shape=NUM_BLOCKS)
dx=ti.Vector([-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0])
dy=ti.Vector([-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0])
dz=ti.Vector([-1.0,-1.0,-1.0,-1.0,1.0,1.0,1.0,1.0])
@ti.kernel
def init():
    dt[None]=1.0/FPS_LIMIT
    for i in range(5):
        for j in range(5):
            idx=i*5+j
            pos[idx]=ti.Vector([(i-2)*7.0,5.0,(j-2)*7.0])
            size[idx]=ti.Vector([rand(1.0)+0.5,0.5+rand(1.0),0.5+rand(1.0)])
            quat[idx]=ti.Vector([1.0,0.0,0.0,0.0])
            mass[idx]=rand(1.0)+1.0
            omega[idx]=ti.Vector([rand(2),rand(2),rand(2)])
            vel[idx]=ti.Vector([-1+rand(2),rand(2)-1,rand(2)-1])

    gravity[None]=ti.Vector([0.0,-GRAVITY,0.0])
    for i in range(NUM_BLOCKS):
        m=mass[i]
        sx,sy,sz=size[i][0],size[i][1],size[i][2]
        inertia[i]=ti.Matrix([
            [m*(sy*sy+sz*sz)/3.0,0.0,0.0],
            [0.0,m*(sx*sx+sz*sz)/3.0,0.0],
            [0.0,0.0,m*(sx*sx+sy*sy)/3.0]
        ])
    ground_size=ti.Vector([50,5,50])
    for i in range(8):
        local_pos=ti.Vector([dx[i],dy[i]-1,dz[i]])
        world_pos=local_pos*ground_size
        ground_vertex[i]=world_pos
    meshes[0]=0;meshes[1]=1;meshes[2]=2
    meshes[3]=0;meshes[4]=2;meshes[5]=3
    meshes[6]=4;meshes[7]=7;meshes[8]=6
    meshes[9]=4;meshes[10]=6;meshes[11]=5
    meshes[12]=0;meshes[13]=4;meshes[14]=5
    meshes[15]=0;meshes[16]=5;meshes[17]=1
    meshes[18]=3;meshes[19]=2;meshes[20]=6
    meshes[21]=3;meshes[22]=6;meshes[23]=7
    meshes[24]=0;meshes[25]=3;meshes[26]=7
    meshes[27]=0;meshes[28]=7;meshes[29]=4
    meshes[30]=1;meshes[31]=5;meshes[32]=6
    meshes[33]=1;meshes[34]=6;meshes[35]=2
    line[0]=0;line[1]=1
    line[2]=1;line[3]=2
    line[4]=2;line[5]=3
    line[6]=3;line[7]=0
    line[8]=4;line[9]=5
    line[10]=5;line[11]=6
    line[12]=6;line[13]=7
    line[14]=7;line[15]=4
    line[16]=0;line[17]=4
    line[18]=1;line[19]=5
    line[20]=2;line[21]=6
    line[22]=3;line[23]=7
    for i in range(1,NUM_BLOCKS):
        for j in range(8):
            vertex_contact_ground[i,j]=0
        for j in range(24):
            line[i*24+j]=line[j]+i*8
        for j in range(36):
            meshes[i*36+j]=meshes[j]+i*8
    for i in range(36):
        ground_mesh[i]=meshes[i]

@ti.kernel
def save_state():
    for i in range(NUM_BLOCKS):
        cache_pos[i]=pos[i]
        cache_quat[i]=quat[i]
        cache_vel[i]=vel[i]
        cache_omega[i]=omega[i]
@ti.kernel
def load_state():
    for i in range(NUM_BLOCKS):
        pos[i]=cache_pos[i]
        quat[i]=cache_quat[i]
        vel[i]=cache_vel[i]
        omega[i]=cache_omega[i]
@ti.func
def norm_func(a:vec3):
    return ti.sqrt(a[0]*a[0]+a[1]*a[1]+a[2]*a[2])
@ti.kernel
def norm_kernel(a:vec3)->ti.f32:
    return norm_func(a)

@ti.kernel
def update_vertex():
    for i in range(NUM_BLOCKS):
        matrix=Quat.as_matrix(quat[i])
        for j in range(8):
            relative_pos=ti.Vector([dx[j],dy[j],dz[j]])
            relative_pos=size[i]*relative_pos
            world_pos=pos[i]+matrix@relative_pos
            vertex_pos[i,j]=world_pos
            
@ti.kernel
def update_single_vertex(i:ti.i32):
    matrix=Quat.as_matrix(quat[i])
    for j in range(8):
        relative_pos=ti.Vector([dx[j],dy[j],dz[j]])
        relative_pos=size[i]*relative_pos
        world_pos=pos[i]+matrix@relative_pos
        vertex_pos[i,j]=world_pos

@ti.kernel
def update_position(delta_t:ti.f32):
    for i in range(NUM_BLOCKS):
        matrix=Quat.as_matrix(quat[i])
        omega_self=matrix.transpose()@omega[i]
        L=inertia[i]@omega_self
        new_omega_self=omega_self+inertia[i].inverse()@L.cross(omega_self)*delta_t
        omega[i]=matrix@new_omega_self
        vel[i]=vel[i]+gravity[None]*delta_t
        pos[i]=pos[i]+vel[i]*delta_t
        quat[i]=Quat.rotate(omega[i],quat[i],delta_t)
    

@ti.kernel
def solve_contact_kernel(i:ti.i32,j:ti.i32,contact_point:vec3,n:vec3,e:ti.f32,friction:ti.f32):
    if e>0:
        r1=contact_point-pos[i]
        r2=contact_point-pos[j]
        matrix1=Quat.as_matrix(quat[i])
        matrix2=Quat.as_matrix(quat[j])
        I1=matrix1@inertia[i]@matrix1.transpose()
        I2=matrix2@inertia[j]@matrix2.transpose()
        temp1=(1+e)*n.dot(vel[i]-vel[j]+omega[i].cross(r1)-omega[j].cross(r2))
        temp2=1/mass[i]+1/mass[j]+(r1.cross(n)).dot(I1.inverse()@(r1.cross(n)))+(r2.cross(n)).dot(I2.inverse()@(r2.cross(n)))
        I_n=temp1/temp2
        I_t1=friction*I_n
        J1=-n*temp1/temp2
        J2=n*temp1/temp2
        vel[i]=vel[i]+J1/mass[i]
        vel[j]=vel[j]+J2/mass[j]
        omega[i]=omega[i]+(matrix1@inertia[i]@matrix1.transpose()).inverse()@r1.cross(J1)
        omega[j]=omega[j]+(matrix2@inertia[j]@matrix2.transpose()).inverse()@r2.cross(J2)
        vel_t_ver1=vel[i]+omega[i].cross(r1)
        vel_t_ver2=vel[j]+omega[j].cross(r2)
        delta_v_t=vel_t_ver1-vel_t_ver2-(vel_t_ver1-vel_t_ver2).dot(n)*n
        t=delta_v_t/norm_func(delta_v_t)
        temp2=1/mass[i]+1/mass[j]+(r1.cross(t)).dot(I1.inverse()@(r1.cross(t)))+(r2.cross(t)).dot(I2.inverse()@(r2.cross(t)))
        I_t2=norm_func(delta_v_t/temp2)
        I_t=ti.min(ti.abs(I_t1),ti.abs(I_t2))
        J1=-t*I_t
        J2=t*I_t
        vel[i]=vel[i]+J1/mass[i]
        vel[j]=vel[j]+J2/mass[j]
        omega[i]=omega[i]+(matrix1@inertia[i]@matrix1.transpose()).inverse()@r1.cross(J1)
        omega[j]=omega[j]+(matrix2@inertia[j]@matrix2.transpose()).inverse()@r2.cross(J2)

@ti.kernel
def distance_kernel(i:ti.i32,j:ti.i32)->ti.f32:
    p=pos[i]-pos[j]
    return ti.sqrt(p[0]*p[0]+p[1]*p[1]+p[2]*p[2])

@ti.func
def distance_func(i,j):
    p=pos[i]-pos[j]
    return ti.sqrt(p[0]*p[0]+p[1]*p[1]+p[2]*p[2])

@ti.kernel
def check_vel(i:ti.i32,j:ti.i32,point1:vec3,point2:vec3)->ti.i32:
    res=0
    if i!=j:
        vel_ver1=vel[i]+omega[i].cross(point1-pos[i])
        vel_ver2=vel[j]+omega[j].cross(point2-pos[j])
        n=point1-point2
        if (vel_ver1-vel_ver2).dot(n)<0:
            res=1
    return res

@ti.kernel
def check_collide_pair():
    len_collide_pair_local=0
    ti.loop_config(serialize=True)
    for i in range(NUM_BLOCKS):
        for j in range(i+1,NUM_BLOCKS):
            dist=distance_func(i,j)
            dist_anticipate=ti.sqrt(size[i].dot(size[i]))+ti.sqrt(size[j].dot(size[j]))+MIN_COLLIDE_DIST
            if dist<dist_anticipate:
                for k in range(8):
                    vertex_temp_1[k]=vertex_pos[i,k]
                    vertex_temp_2[k]=vertex_pos[j,k]
                collide_n,witness_ver1,witness_ver2,is_collide=check_collide_func(vertex_temp_1,vertex_temp_2)
                if is_collide:
                    collide_pair[len_collide_pair_local]=ti.Vector([i,j])
                    len_collide_pair_local+=1
    len_collide_pair[None]=len_collide_pair_local

@ti.kernel
def check_close_pair():
    len_collide_pair_local=0
    ti.loop_config(serialize=True)
    for i in range(NUM_BLOCKS):
        for j in range(i+1,NUM_BLOCKS):
            dist=distance_func(i,j)
            dist_anticipate=ti.sqrt(size[i].dot(size[i]))+ti.sqrt(size[j].dot(size[j]))+MIN_COLLIDE_DIST
            if dist<dist_anticipate:
                for k in range(8):
                    vertex_temp_1[k]=vertex_pos[i,k]
                    vertex_temp_2[k]=vertex_pos[j,k]
                collide_n,witness_ver1,witness_ver2,is_collide=check_collide_func(vertex_temp_1,vertex_temp_2)
                dist=ti.sqrt((witness_ver1-witness_ver2).dot(witness_ver1-witness_ver2))
                if dist<MIN_COLLIDE_DIST:
                    collide_pair[len_collide_pair_local]=ti.Vector([i,j])
                    len_collide_pair_local+=1
    len_collide_pair[None]=len_collide_pair_local
@ti.kernel
def protect_ground():
    for i in range(NUM_BLOCKS):
        min_y=1.0
        for j in range(8):
            if min_y>vertex_pos[i,j][1]:
                min_y=vertex_pos[i,j][1]
        if min_y<0.0:
            pos[i][1]-=(-1e-4+min_y)

@ti.kernel
def check_collide_ground(EPS:ti.f32):
    for i in range(NUM_BLOCKS):
        for j in range(8):
            vertex_contact_ground[i,j]=0
    local_len_collide=0
    ti.loop_config(serialize=True)
    for i in range(NUM_BLOCKS):
        for j in range(8):
            r=-pos[i]+vertex_pos[i,j]
            vel_point=vel[i]+omega[i].cross(r)
            if vertex_pos[i,j][1]<EPS:
                if ti.abs(vel_point[1])<1e-2:
                    vertex_contact_ground[i,j]=1
                else:
                    if vel_point[1]<0:
                        collide_pair[local_len_collide]=ti.Vector([i,j])
                        local_len_collide+=1
    len_collide_pair[None]=local_len_collide
    
@ti.kernel
def solve_collide_ground_kernel():
    for i in range(NUM_BLOCKS):
        for j in range(8):
            vertex_contact_ground[i,j]=0
    local_len_collide=0
    ti.loop_config(serialize=True)
    for i in range(NUM_BLOCKS):
        min_y=MIN_COLLIDE_DIST
        impact_j=-1
        for j in range(8):
            r=-pos[i]+vertex_pos[i,j]
            vel_point=vel[i]+omega[i].cross(r)
            if vertex_pos[i,j][1]<MIN_COLLIDE_DIST:
                if ti.abs(vel_point[1])<1e-2:
                    vertex_contact_ground[i,j]=1
                elif vel_point[1]<0 and vertex_pos[i,j][1]<min_y:
                    min_y=vertex_pos[i,j][1]
                    impact_j=j
                    collide_pair[local_len_collide]=ti.Vector([i,j])
        if impact_j>=0:
            local_len_collide+=1
    ti.loop_config(serialize=True)
    for i in range(local_len_collide):
        block_idx,vertex_idx=collide_pair[i][0],collide_pair[i][1]
        r=-pos[block_idx]+vertex_pos[block_idx,vertex_idx]
        vel_point=vel[block_idx]+omega[block_idx].cross(r)
        if vel_point[1]<0:
            n=ti.Vector([0.0,1.0,0.0])
            t=vel_point-vel_point.dot(n)*n
            matrix=Quat.as_matrix(quat[block_idx])
            I=matrix@inertia[block_idx]@matrix.transpose()
            I_n=n*ti.abs((1+GROUND_RESTITUTION)*vel_point[1]/(1/mass[block_idx]+(r.cross(n)).dot(I.inverse()@(r.cross(n)))))
            vel[block_idx]+=I_n/mass[block_idx]
            omega[block_idx]+=I.inverse()@(r.cross(I_n))
            if norm_func(t)>1e-5:
                t=t/norm_func(t)
                I_t=t*ti.abs(GROUND_FRICTION*norm_func(I_n))
                I_t=t*ti.min(norm_func(I_t),ti.abs(vel_point.dot(t)/(1/mass[block_idx]+(r.cross(t)).dot(I.inverse()@(r.cross(t))))))
                if vel_point.dot(t)>0:
                    I_t=-I_t
                vel[block_idx]+=I_t/mass[block_idx]
                omega[block_idx]+=I.inverse()@(r.cross(I_t))
        

@ti.kernel
def query_pair_info(i:ti.i32,j:ti.i32):
    if i!=j:
        for k in range(8):
            vertex_temp_1[k]=vertex_pos[i,k]
            vertex_temp_2[k]=vertex_pos[j,k]
        collide_n,witness_ver1,witness_ver2,is_collide=check_collide_func(vertex_temp_1,vertex_temp_2)
        pair_collide_n[None]=collide_n
        pair_witness_1[None]=witness_ver1
        pair_witness_2[None]=witness_ver2
    
def solve_collide_block_iterate():
    check_close_pair()
    pair_cnt=len_collide_pair[None]
    for k in range(pair_cnt):
        i=collide_pair[k][0]
        j=collide_pair[k][1]
        query_pair_info(i,j)
        witness_ver1=pair_witness_1[None]
        witness_ver2=pair_witness_2[None]
        diff=witness_ver1-witness_ver2
        dist=norm_kernel(diff)
        collide_n=diff/dist
        if check_vel(i,j,witness_ver1,witness_ver2)==0:
            continue
        contact_point=(witness_ver1+witness_ver2)*0.5
        solve_contact_kernel(i,j,contact_point,collide_n,BLOCK_RESTITUTION,BLOCK_FRICTION)

def solve_collide_block_matrix():
    check_close_pair()
    pair_cnt=len_collide_pair[None]
    if pair_cnt==0:
        return
    orit=[]
    contact_vel=[]
    vali_pair=[]
    Rotate_matrix1=[]
    Rotate_matrix2=[]
    for k in range(pair_cnt):
        i=collide_pair[k][0]
        j=collide_pair[k][1]
        query_pair_info(i,j)
        witness_ver1=pair_witness_1[None]
        witness_ver2=pair_witness_2[None]
        diff=witness_ver1-witness_ver2
        dist=norm_kernel(diff)
        collide_n=diff/dist
        contact_point=(witness_ver1+witness_ver2)*0.5
        if check_vel(i,j,witness_ver1,witness_ver2)==0:
            continue
        vali_pair.append(k)
        orit.append(collide_n)
        vel_contact=collide_n.dot(vel[j]-vel[i]+omega[j].cross(witness_ver2-pos[j])-omega[i].cross(witness_ver1-pos[i]))
        contact_vel.append(vel_contact*(1+BLOCK_RESTITUTION))
        Rotate_matrix1.append(Mat.cross_to_matrix_kernel(witness_ver1-pos[i]))
        Rotate_matrix2.append(Mat.cross_to_matrix_kernel(witness_ver2-pos[j]))
    len_vali_pair=len(vali_pair)
    if len_vali_pair==0:
        return
    matrix=ti.Matrix(np.zeros([len_vali_pair,len_vali_pair]),ti.f32)
    for k in range(len_vali_pair):
        k_count=vali_pair[k]
        i=collide_pair[k_count][0]
        j=collide_pair[k_count][1]
        query_pair_info(i,j)
        witness_ver1=pair_witness_1[None]
        witness_ver2=pair_witness_2[None]
        r1=witness_ver1-pos[i]
        r2=witness_ver2-pos[j]
        R1=Quat.as_matrix_kernel(quat[i])
        J1=R1@inertia[i]@R1.transpose()
        R2=Quat.as_matrix_kernel(quat[j])
        J2=R2@inertia[j]@R2.transpose()
        J1_inverse=J1.inverse()
        J2_inverse=J2.inverse()
        R1=Mat.cross_to_matrix_kernel(r1)
        R2=Mat.cross_to_matrix_kernel(r2)
        for k1 in range(len_vali_pair):
            k1_count=vali_pair[k1]
            i1,j1=collide_pair[k1_count][0],collide_pair[k1_count][1]
            if i1==i:# j1 to i
                matrix[k1,k]+=(1/mass[i]*orit[k1].dot(orit[k])-orit[k1].dot(Rotate_matrix1[k1]@J1_inverse@R1@orit[k]))
            if j1==i:# i to i1
                matrix[k1,k]-=(1/mass[i]*orit[k1].dot(orit[k])-orit[k1].dot(Rotate_matrix2[k1]@J1_inverse@R1@orit[k]))
            if i1==j:# i1 to j
                matrix[k1,k]-=(1/mass[j]*orit[k1].dot(orit[k])-orit[k1].dot(Rotate_matrix1[k1]@J2_inverse@R2@orit[k]))
            if j1==j:# j to i1
                matrix[k1,k]+=(1/mass[j]*orit[k1].dot(orit[k])-orit[k1].dot(Rotate_matrix2[k1]@J2_inverse@R2@orit[k]))
    matrix=matrix+MATRIX_EPSILON*ti.Matrix.diag(len_vali_pair,1.0)
    contact_vel=ti.Vector(contact_vel)
    impulse=matrix.inverse()@contact_vel
    for k_count in range(len_vali_pair):
        k=vali_pair[k_count]
        i=collide_pair[k][0]
        j=collide_pair[k][1]
        query_pair_info(i,j)
        witness_ver1=pair_witness_1[None]
        witness_ver2=pair_witness_2[None]
        diff=witness_ver1-witness_ver2
        dist=norm_kernel(diff)
        collide_n=diff/dist
        r1=witness_ver1-pos[i]
        r2=witness_ver2-pos[j]
        R1=Quat.as_matrix_kernel(quat[i])
        J1=R1@inertia[i]@R1.transpose()
        R2=Quat.as_matrix_kernel(quat[j])
        J2=R2@inertia[j]@R2.transpose()
        vel[i]+=impulse[k_count]*collide_n/mass[i]
        vel[j]-=impulse[k_count]*collide_n/mass[j]
        omega[i]+=J1.inverse()@(r1.cross(impulse[k_count]*collide_n))
        omega[j]-=J2.inverse()@(r2.cross(impulse[k_count]*collide_n))
        vel_contact=vel[j]-vel[i]+omega[j].cross(witness_ver2-pos[j])-omega[i].cross(witness_ver1-pos[i])
        t=vel_contact-vel_contact.dot(collide_n)*collide_n
        if norm_kernel(t)>1e-5:
            t=t/norm_kernel(t)
            I_t1=ti.abs(BLOCK_FRICTION*impulse[k_count])
            temp=1/mass[i]+1/mass[j]+(r1.cross(t)).dot(J1.inverse()@(r1.cross(t)))+(r2.cross(t)).dot(J2.inverse()@(r2.cross(t)))
            I_t2=ti.abs(vel_contact.dot(t)/temp)
            I_final=ti.min(I_t1,I_t2)
            vel[i]+=I_final*t/mass[i]
            vel[j]-=I_final*t/mass[j]
            omega[i]+=J1.inverse()@(r1.cross(I_final*t))
            omega[j]-=J2.inverse()@(r2.cross(I_final*t))

@ti.kernel
def solve_ground_support_kernel():
    n=ti.Vector([0.0,1.0,0.0])
    ti.loop_config(serialize=True)
    for i in range(NUM_BLOCKS):
        for j in range(8):
            if vertex_contact_ground[i,j]:
                r=vertex_pos[i,j]-pos[i]
                contact_vel=vel[i]+omega[i].cross(r)
                if contact_vel[1]<0:
                    t=contact_vel-contact_vel.dot(n)*n
                    matrix=Quat.as_matrix(quat[i])
                    I=matrix@inertia[i]@matrix.transpose()
                    I_n=n*ti.abs(1.01*contact_vel[1]/(1/mass[i]+(r.cross(n)).dot(I.inverse()@(r.cross(n)))))
                    vel[i]+=I_n/mass[i]
                    omega[i]+=I.inverse()@(r.cross(I_n))
                    if norm_func(t)>1e-5:
                        t=t/norm_func(t)
                        I_t=t*ti.abs(GROUND_FRICTION*norm_func(I_n))
                        I_t=t*ti.min(norm_func(I_t),ti.abs(contact_vel.dot(t)/(1/mass[i]+(r.cross(t)).dot(I.inverse()@(r.cross(t))))))
                        if contact_vel.dot(t)>0:
                            I_t=-I_t
                        vel[i]+=I_t/mass[i]
                        omega[i]+=I.inverse()@(r.cross(I_t))

def solve_ground_kernel():
    for _ in range(GROUND_SOLVER_ITERS):
        check_collide_ground(MIN_COLLIDE_DIST)
        if len_collide_pair[None]>0:
            solve_collide_ground_kernel()
            update_vertex()
        solve_ground_support_kernel()
        update_vertex()
    protect_ground()
    update_vertex()
    
def forward(delta_time:ti.f32,depth:ti.i32):
    if delta_time<=MIN_BINARY_TIME or depth>=MAX_CCD_ITERATION:
        update_position(delta_time)
        update_vertex()
        solve_ground_kernel()
        return
    save_state()
    update_position(delta_time)
    update_vertex()
    check_collide_ground(0.0)
    flag=0
    if len_collide_pair[None]!=0:
        flag=1
    check_collide_pair()
    if len_collide_pair[None]!=0:
        flag=1
    if flag==0:
        solve_ground_kernel()
        return
    load_state()
    update_vertex()
    solve_collide_block_iterate()
    half_dt=delta_time*0.5
    forward(half_dt,depth+1)
    forward(delta_time-half_dt,depth+1)

@ti.func
def rand(max=1.0)->ti.f32:
    return ti.random()*max

@ti.kernel
def flatten():
    for i in range(NUM_BLOCKS):
        for j in range(8):
            vertex_pos_flatten[i*8+j]=vertex_pos[i,j]

def render_blocks(scene,mesh=True,lines=True):
    flatten()
    if lines:
        scene.lines(vertex_pos_flatten,1,line,color=(0.28, 0.68, 0.99))
    if mesh:
        scene.mesh(vertex_pos_flatten,meshes,color=(0.68, 0.26, 0.19))
    scene.particles(vertex_pos_flatten,color=(0.28, 0.68, 0.99),radius=0.01)

def render_ground(scene):
    scene.mesh(ground_vertex,ground_mesh,color=(1.0,1.0,1.0))

def warmup():
    save_state()
    load_state()
    zero=ti.Vector([0.0,0.0,0.0])
    solve_contact_kernel(0,0,zero,zero,-1,BLOCK_FRICTION)
    forward(0.0,0)
    protect_ground()
    flatten()
    check_collide_pair()
    check_close_pair()
    check_vel(0,0,zero,zero)
    solve_collide_block_iterate()
    check_collide_ground(0)
    solve_collide_ground_kernel()
    solve_ground_support_kernel()
    query_pair_info(0,0)
    Quat.as_matrix_kernel(quat[0])
    Mat.cross_to_matrix_kernel(zero)
    
def main():
    window=ti.ui.Window("demo",res=(1024,768),vsync=True,fps_limit=FPS_LIMIT)
    canvas=window.get_canvas()
    scene=window.get_scene()
    camera=ti.ui.Camera()
    camera.position(8.0,10.0,6.0)
    camera.lookat(0.0,0.0,0.0)
    camera.up(0.0,1.0,0.0)
    init()
    update_vertex()
    warmup()
    flag=0
    last_time=time.perf_counter()
    while window.running:
        now=time.perf_counter()
        dt[None]=now-last_time
        if dt[None]>1/FPS_LIMIT:
            dt[None]=1/FPS_LIMIT
        last_time=now
        if flag:
            gravity[None]=ti.Vector([0.0,GRAVITY,0.0])
        else:
            gravity[None]=ti.Vector([0.0,-GRAVITY,0.0])
        if window.get_event(ti.ui.PRESS):
            if window.event.key==ti.ui.LMB:
                flag=1-flag
        camera.track_user_inputs(window,movement_speed=0.03,hold_key=ti.ui.RMB)
        forward(dt[None],0)
        scene.set_camera(camera)
        scene.ambient_light((0.6,0.6,0.6))
        scene.point_light(pos=(8.0,8.0,8.0),color=(1.0,1.0,1.0))
        render_blocks(scene,mesh=True,lines=True)
        render_ground(scene)
        canvas.scene(scene)
        window.show()
if __name__=="__main__":
    main()