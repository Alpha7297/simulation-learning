import taichi as ti
ti.init(arch=ti.cpu)
import Mat
import Quat
import numpy as np
from check_collide import check_collide_kernel,check_collide_func
import time
BETA=0.1
MATRIX_EPSILON=1e-4
NUM_BLOCKS=3
NUM_STRINGS=1
NUM_JOINTS=2
BLOCK_RESTITUTION=0.9
BLOCK_FRICTION=0.1
MIN_BINARY_TIME=1e-5
FPS_LIMIT=60
MIN_COLLIDE_DIST=1e-2
MIN_COLLIDE_SPEED=1e-5
GRAVITY=3.0
#taichi类型
vec3=ti.types.vector(3,ti.f32)
vec4=ti.types.vector(4,ti.f32)
mat3=ti.types.matrix(3,3,ti.f32)

#基础参数，各个点坐标
pos=ti.Vector.field(3,dtype=ti.f32,shape=NUM_BLOCKS)
size=ti.Vector.field(3,dtype=ti.f32,shape=NUM_BLOCKS)
quat=ti.Vector.field(4,dtype=ti.f32,shape=NUM_BLOCKS)
vertex_pos=ti.Vector.field(3,dtype=ti.f32,shape=(NUM_BLOCKS,8))
vel=ti.Vector.field(3,dtype=ti.f32,shape=NUM_BLOCKS)
omega=ti.Vector.field(3,dtype=ti.f32,shape=NUM_BLOCKS)
inertia=ti.Matrix.field(3,3,dtype=ti.f32,shape=NUM_BLOCKS)
mass=ti.field(dtype=ti.f32,shape=NUM_BLOCKS)
gravity=ti.Vector.field(3,dtype=ti.f32,shape=())

#方块渲染
block_mesh_indices=ti.field(dtype=ti.i32,shape=36*NUM_BLOCKS)
block_line_indices=ti.field(dtype=ti.i32,shape=24*NUM_BLOCKS)
vertex_pos_flatten=ti.Vector.field(3,dtype=ti.f32,shape=(8*NUM_BLOCKS))

#铰链
joint_bind=ti.Vector.field(2,dtype=ti.i32,shape=(NUM_JOINTS,2))
joint_pos=ti.Vector.field(3,dtype=ti.f32,shape=(NUM_JOINTS))

#绳子
string_bind=ti.Vector.field(2,dtype=ti.i32,shape=(NUM_STRINGS,2))
string_pos=ti.Vector.field(3,dtype=ti.f32,shape=(NUM_STRINGS,2))
string_leng=ti.field(dtype=ti.f32,shape=(NUM_STRINGS))

#绳子渲染
string_pos_flatten=ti.Vector.field(3,dtype=ti.f32,shape=NUM_STRINGS*2)
string_line_indices=ti.field(dtype=ti.i32,shape=NUM_STRINGS*2)

#check_collide
block_bind=ti.field(dtype=ti.i32,shape=(NUM_BLOCKS,NUM_BLOCKS))

#储存碰撞对
pair_collide_n=ti.Vector.field(3,dtype=ti.f32,shape=())
pair_witness_1=ti.Vector.field(3,dtype=ti.f32,shape=())
pair_witness_2=ti.Vector.field(3,dtype=ti.f32,shape=())
len_collide_pair=ti.field(dtype=ti.i32,shape=())
collide_pair=ti.Vector.field(2,dtype=ti.i32,shape=8*NUM_BLOCKS)

#碰撞对临时变量
vertex_temp_1=ti.Vector.field(3,dtype=ti.f32,shape=8)
vertex_temp_2=ti.Vector.field(3,dtype=ti.f32,shape=8)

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
    pos[0]=ti.Vector([1.0,1.0,1.0])
    vel[0]=ti.Vector([0.0,0.0,0.0])
    omega[0]=ti.Vector([0.0,0.0,0.0])
    quat[0]=ti.Vector([1.0,0.0,0.0,0.0])
    size[0]=ti.Vector([2,1,1])
    mass[0]=4
    joint_bind[0,0]=ti.Vector([-1,-1])
    joint_bind[0,1]=ti.Vector([0,0])
    joint_pos[0]=ti.Vector([0,0,0])
    pos[1]=ti.Vector([5.0,-1.0,3.0])
    vel[1]=ti.Vector([0.0,0.0,0.0])
    omega[1]=ti.Vector([0.0,0.0,0.0])
    quat[1]=ti.Vector([1.0,0.0,0.0,0.0])
    size[1]=ti.Vector([2,1,1])
    mass[1]=4
    joint_bind[1,0]=ti.Vector([0,7])
    joint_bind[1,1]=ti.Vector([1,1])
    
    block_bind[0,1]=1
    block_bind[1,0]=1
    
    pos[2]=ti.Vector([-7.5,1.0,1.0])
    vel[2]=ti.Vector([0.0,0.0,0.0])
    omega[2]=ti.Vector([0.0,0.0,0.0])
    quat[2]=ti.Vector([1.0,0.0,0.0,0.0])
    size[2]=ti.Vector([1,1,1])
    mass[2]=1
    string_pos[0,0]=ti.Vector([-2,0,0])
    string_bind[0,0]=ti.Vector([-1,-1])
    string_bind[0,1]=ti.Vector([2,3])
    string_leng[0]=4.5
    
    gravity[None]=ti.Vector([0.0,-GRAVITY,0.0])
    for i in range(NUM_BLOCKS):
        m=mass[i]
        sx,sy,sz=size[i][0],size[i][1],size[i][2]
        inertia[i]=ti.Matrix([
            [m*(sy*sy+sz*sz)/3.0,0.0,0.0],
            [0.0,m*(sx*sx+sz*sz)/3.0,0.0],
            [0.0,0.0,m*(sx*sx+sy*sy)/3.0]
        ])
    #渲染
    block_mesh_indices[0]=0;block_mesh_indices[1]=1;block_mesh_indices[2]=2
    block_mesh_indices[3]=0;block_mesh_indices[4]=2;block_mesh_indices[5]=3
    block_mesh_indices[6]=4;block_mesh_indices[7]=7;block_mesh_indices[8]=6
    block_mesh_indices[9]=4;block_mesh_indices[10]=6;block_mesh_indices[11]=5
    block_mesh_indices[12]=0;block_mesh_indices[13]=4;block_mesh_indices[14]=5
    block_mesh_indices[15]=0;block_mesh_indices[16]=5;block_mesh_indices[17]=1
    block_mesh_indices[18]=3;block_mesh_indices[19]=2;block_mesh_indices[20]=6
    block_mesh_indices[21]=3;block_mesh_indices[22]=6;block_mesh_indices[23]=7
    block_mesh_indices[24]=0;block_mesh_indices[25]=3;block_mesh_indices[26]=7
    block_mesh_indices[27]=0;block_mesh_indices[28]=7;block_mesh_indices[29]=4
    block_mesh_indices[30]=1;block_mesh_indices[31]=5;block_mesh_indices[32]=6
    block_mesh_indices[33]=1;block_mesh_indices[34]=6;block_mesh_indices[35]=2
    block_line_indices[0]=0;block_line_indices[1]=1
    block_line_indices[2]=1;block_line_indices[3]=2
    block_line_indices[4]=2;block_line_indices[5]=3
    block_line_indices[6]=3;block_line_indices[7]=0
    block_line_indices[8]=4;block_line_indices[9]=5
    block_line_indices[10]=5;block_line_indices[11]=6
    block_line_indices[12]=6;block_line_indices[13]=7
    block_line_indices[14]=7;block_line_indices[15]=4
    block_line_indices[16]=0;block_line_indices[17]=4
    block_line_indices[18]=1;block_line_indices[19]=5
    block_line_indices[20]=2;block_line_indices[21]=6
    block_line_indices[22]=3;block_line_indices[23]=7
    for i in range(1,NUM_BLOCKS):
        for j in range(24):
            block_line_indices[i*24+j]=block_line_indices[j]+i*8
        for j in range(36):
            block_mesh_indices[i*36+j]=block_mesh_indices[j]+i*8
    for i in range(NUM_STRINGS):
        string_line_indices[i*2]=i*2
        string_line_indices[i*2+1]=i*2+1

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
def update_speed(dt:ti.f32):
    for i in range(NUM_BLOCKS):
        matrix=Quat.as_matrix(quat[i])
        omega_self=matrix.transpose()@omega[i]
        L=inertia[i]@omega_self
        new_omega_self=omega_self+inertia[i].inverse()@L.cross(omega_self)*dt
        omega[i]=matrix@new_omega_self
        vel[i]=vel[i]+gravity[None]*dt

@ti.kernel
def update_position(dt:ti.f32):
    for i in range(NUM_BLOCKS):
        pos[i]=pos[i]+vel[i]*dt
        quat[i]=Quat.rotate(omega[i],quat[i],dt)
        matrix=Quat.as_matrix(quat[i])
        for j in range(8):
            relative_pos=ti.Vector([dx[j],dy[j],dz[j]])
            relative_pos=size[i]*relative_pos
            world_pos=pos[i]+matrix@relative_pos
            vertex_pos[i,j]=world_pos
    for i in range(NUM_JOINTS):
        if joint_bind[i,0][0]!=-1:
            joint_pos[i]=vertex_pos[joint_bind[i,0][0],joint_bind[i,0][1]]
    for i in range(NUM_STRINGS):
        block_id1,vertex_id1=string_bind[i,0][0],string_bind[i,0][1]
        block_id2,vertex_id2=string_bind[i,1][0],string_bind[i,1][1]
        if block_id1!=-1:
            string_pos[i,0]=vertex_pos[block_id1,vertex_id1]
        string_pos[i,1]=vertex_pos[block_id2,vertex_id2]

@ti.kernel
def distance_kernel(a:vec3,b:vec3)->ti.f32:
    p=a-b
    return ti.sqrt(p[0]*p[0]+p[1]*p[1]+p[2]*p[2])

@ti.func
def distance_func(i,j):
    p=pos[i]-pos[j]
    return ti.sqrt(p[0]*p[0]+p[1]*p[1]+p[2]*p[2])

@ti.kernel
def find_penetrate_pair():
    len_collide_pair_local=0
    ti.loop_config(serialize=True)
    for i in range(NUM_BLOCKS):
        for j in range(i+1,NUM_BLOCKS):
            if block_bind[i,j]==1:
                continue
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
def find_collide_pair():
    len_collide_pair_local=0
    ti.loop_config(serialize=True)
    for i in range(NUM_BLOCKS):
        for j in range(i+1,NUM_BLOCKS):
            if block_bind[i,j]==1:
                continue
            dist=distance_func(i,j)
            dist_anticipate=ti.sqrt(size[i].dot(size[i]))+ti.sqrt(size[j].dot(size[j]))+MIN_COLLIDE_DIST
            if dist<dist_anticipate:
                for k in range(8):
                    vertex_temp_1[k]=vertex_pos[i,k]
                    vertex_temp_2[k]=vertex_pos[j,k]
                collide_n,witness_ver1,witness_ver2,is_collide=check_collide_func(vertex_temp_1,vertex_temp_2)
                dist=ti.sqrt((witness_ver1-witness_ver2).dot(witness_ver1-witness_ver2))
                delta_vel=vel[j]-vel[i]+omega[j].cross(witness_ver1-pos[j])-omega[i].cross(witness_ver2-pos[i])
                collide_n=witness_ver1-witness_ver2
                if norm_func(collide_n)>1e-5:
                    collide_n=collide_n/norm_func(collide_n)
                if dist<MIN_COLLIDE_DIST and delta_vel.dot(collide_n)>MIN_COLLIDE_SPEED:
                    collide_pair[len_collide_pair_local]=ti.Vector([i,j])
                    len_collide_pair_local+=1
    len_collide_pair[None]=len_collide_pair_local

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

def vec3_to_numpy(v):
    return np.array([float(v[0]),float(v[1]),float(v[2])],dtype=np.float32)

def mat3_to_numpy(m):
    return np.array([[float(m[i,j]) for j in range(3)] for i in range(3)],dtype=np.float32)

def quat_to_matrix_numpy(q):
    w=float(q[0])
    x=float(q[1])
    y=float(q[2])
    z=float(q[3])
    return np.array([
        [1.0-2.0*(y*y+z*z),2.0*(x*y-z*w),2.0*(x*z+y*w)],
        [2.0*(x*y+z*w),1.0-2.0*(x*x+z*z),2.0*(y*z-x*w)],
        [2.0*(x*z-y*w),2.0*(y*z+x*w),1.0-2.0*(x*x+y*y)]
    ],dtype=np.float32)

def cross_to_matrix_numpy(v):
    x=float(v[0])
    y=float(v[1])
    z=float(v[2])
    return np.array([
        [0.0,-z,y],
        [z,0.0,-x],
        [-y,x,0.0]
    ],dtype=np.float32)

def solve_collision(dt:ti.f32):
    zero=ti.Vector([0.0,0.0,0.0])
    find_collide_pair()
    pair_cnt=len_collide_pair[None]
    matrix_size=pair_cnt
    orit=[]
    contact_vel=[]
    valid_string=[]
    pair_idx1=[]
    pair_idx2=[]
    pair_pos1=[]
    pair_pos2=[]
    Rotate_matrix1=[]
    Rotate_matrix2=[]
    for k in range(pair_cnt):
        i=collide_pair[k][0]
        j=collide_pair[k][1]
        query_pair_info(i,j)
        ver1=pair_witness_1[None]
        ver2=pair_witness_2[None]
        diff=ver1-ver2
        dist=norm_kernel(diff)
        collide_n=diff/dist
        vel_contact=collide_n.dot(vel[j]-vel[i]+omega[j].cross(ver2-pos[j])-omega[i].cross(ver1-pos[i]))
        orit.append(collide_n)
        contact_vel.append(vel_contact*(1+BLOCK_RESTITUTION))
        pair_idx1.append(i)
        pair_idx2.append(j)
        pair_pos1.append(ver1)
        pair_pos2.append(ver2)
        R1=cross_to_matrix_numpy(ver1-pos[i])
        R2=cross_to_matrix_numpy(ver2-pos[j])
        Rotate_matrix1.append(R1)
        Rotate_matrix2.append(R2)
    for k in range(NUM_JOINTS):
        i=joint_bind[k,0][0]
        j=joint_bind[k,1][0]
        ver1=joint_pos[k]
        ver2=vertex_pos[j,joint_bind[k,1][1]]
        dist=distance_kernel(ver1,ver2)
        vel1,vel2=zero,zero
        if i!=-1:
            vel1=vel[i]+omega[i].cross(ver1-pos[i])
        R1=None
        if i!=-1:
            R1=cross_to_matrix_numpy(ver1-pos[i])
        else:
            R1=cross_to_matrix_numpy(zero)
        R2=cross_to_matrix_numpy(ver2-pos[j])
        for _ in range(3):
            Rotate_matrix1.append(R1)
            Rotate_matrix2.append(R2)
        vel2=vel[j]+omega[j].cross(ver2-pos[j])
        delta_vel=vel2-vel1+BETA/dt*(ver2-ver1)
        orit.append(ti.Vector([1.0,0.0,0.0]))
        contact_vel.append(delta_vel.dot(orit[-1]))
        orit.append(ti.Vector([0.0,1.0,0.0]))
        contact_vel.append(delta_vel.dot(orit[-1]))
        orit.append(ti.Vector([0.0,0.0,1.0]))
        contact_vel.append(delta_vel.dot(orit[-1]))
        for _ in range(3):
            pair_idx1.append(i)
            pair_idx2.append(j)
            pair_pos1.append(ver1)
            pair_pos2.append(ver2)
            matrix_size+=1
    for k in range(NUM_STRINGS):
        i=string_bind[k,0][0]
        j=string_bind[k,1][0]
        ver1=string_pos[k,0]
        ver2=string_pos[k,1]
        dist=distance_kernel(ver1,ver2)
        collide_n=(ver2-ver1)/dist
        vel1,vel2=zero,zero
        if i!=-1:
            vel1=vel[i]+omega[i].cross(ver1-pos[i])
        vel2=vel[j]+omega[j].cross(ver2-pos[j])
        delta_vel=(vel2-vel1).dot(collide_n)+BETA/dt*(dist-string_leng[k])
        if dist>string_leng[k]-MIN_COLLIDE_DIST and delta_vel>MIN_COLLIDE_SPEED:
            valid_string.append(k)
            orit.append(collide_n)
            contact_vel.append(delta_vel)
            pair_idx1.append(i)
            pair_idx2.append(j)
            pair_pos1.append(ver1)
            pair_pos2.append(ver2)
            matrix_size+=1
            R1=None
            if i!=-1:
                R1=cross_to_matrix_numpy(ver1-pos[i])
            else:
                R1=cross_to_matrix_numpy(zero)
            R2=cross_to_matrix_numpy(ver2-pos[j])
            Rotate_matrix1.append(R1)
            Rotate_matrix2.append(R2)
    if matrix_size==0:
        return
    matrix=np.zeros([matrix_size,matrix_size],dtype=np.float32)
    for k in range(matrix_size):
        i,j=0,0
        orit_k=vec3_to_numpy(orit[k])
        i=pair_idx1[k]
        j=pair_idx2[k]
        if i==-1:
                ver2=pair_pos2[k]
                r2=vec3_to_numpy(ver2-pos[j])
                R2=quat_to_matrix_numpy(quat[j])
                J2=R2@mat3_to_numpy(inertia[j])@R2.transpose()
                J2_inverse=np.linalg.inv(J2).astype(np.float32)
                R2=cross_to_matrix_numpy(r2)
                for k1 in range(matrix_size):
                    i1,j1=pair_idx1[k1],pair_idx2[k1]
                    orit_k1=vec3_to_numpy(orit[k1])
                    if i1==j:# i1 to j
                        matrix[k1,k]-=(1/float(mass[j])*np.dot(orit_k1,orit_k)-np.dot(orit_k1,Rotate_matrix1[k1]@J2_inverse@R2@orit_k))
                    if j1==j:# j to i1
                        matrix[k1,k]+=(1/float(mass[j])*np.dot(orit_k1,orit_k)-np.dot(orit_k1,Rotate_matrix2[k1]@J2_inverse@R2@orit_k))
        else:
                ver1=pair_pos1[k]
                ver2=pair_pos2[k]
                r1=vec3_to_numpy(ver1-pos[i])
                r2=vec3_to_numpy(ver2-pos[j])
                R1=quat_to_matrix_numpy(quat[i])
                J1=R1@mat3_to_numpy(inertia[i])@R1.transpose()
                R2=quat_to_matrix_numpy(quat[j])
                J2=R2@mat3_to_numpy(inertia[j])@R2.transpose()
                J1_inverse=np.linalg.inv(J1).astype(np.float32)
                J2_inverse=np.linalg.inv(J2).astype(np.float32)
                R1=cross_to_matrix_numpy(r1)
                R2=cross_to_matrix_numpy(r2)
                for k1 in range(matrix_size):
                    i1,j1=pair_idx1[k1],pair_idx2[k1]
                    orit_k1=vec3_to_numpy(orit[k1])
                    if i1==i:# j1 to i
                        matrix[k1,k]+=(1/float(mass[i])*np.dot(orit_k1,orit_k)-np.dot(orit_k1,Rotate_matrix1[k1]@J1_inverse@R1@orit_k))
                    if j1==i:# i to i1
                        matrix[k1,k]-=(1/float(mass[i])*np.dot(orit_k1,orit_k)-np.dot(orit_k1,Rotate_matrix2[k1]@J1_inverse@R1@orit_k))
                    if i1==j:# i1 to j
                        matrix[k1,k]-=(1/float(mass[j])*np.dot(orit_k1,orit_k)-np.dot(orit_k1,Rotate_matrix1[k1]@J2_inverse@R2@orit_k))
                    if j1==j:# j to i1
                        matrix[k1,k]+=(1/float(mass[j])*np.dot(orit_k1,orit_k)-np.dot(orit_k1,Rotate_matrix2[k1]@J2_inverse@R2@orit_k))
    matrix=matrix+MATRIX_EPSILON*np.eye(matrix_size,dtype=np.float32)
    contact_vel=np.array(contact_vel,dtype=np.float32)
    impulse=np.linalg.solve(matrix,contact_vel).astype(np.float32)
    impulse=ti.Vector(impulse.tolist())
    for k in range(matrix_size):
        i,j=0,0
        if k<pair_cnt:
            i=collide_pair[k][0]
            j=collide_pair[k][1]
            query_pair_info(i,j)
            ver1=pair_witness_1[None]
            ver2=pair_witness_2[None]
            diff=ver1-ver2
            dist=norm_kernel(diff)
            collide_n=diff/dist
            r1=ver1-pos[i]
            r2=ver2-pos[j]
            R1=Quat.as_matrix_kernel(quat[i])
            J1=R1@inertia[i]@R1.transpose()
            R2=Quat.as_matrix_kernel(quat[j])
            J2=R2@inertia[j]@R2.transpose()
            vel[i]+=impulse[k]*collide_n/mass[i]
            vel[j]-=impulse[k]*collide_n/mass[j]
            omega[i]+=J1.inverse()@(r1.cross(impulse[k]*collide_n))
            omega[j]-=J2.inverse()@(r2.cross(impulse[k]*collide_n))
            vel_contact=vel[j]-vel[i]+omega[j].cross(ver2-pos[j])-omega[i].cross(ver1-pos[i])
            t=vel_contact-vel_contact.dot(collide_n)*collide_n
            if norm_kernel(t)>1e-5:
                t=t/norm_kernel(t)
                I_t1=ti.abs(BLOCK_FRICTION*impulse[k])
                temp=1/mass[i]+1/mass[j]+(r1.cross(t)).dot(J1.inverse()@(r1.cross(t)))+(r2.cross(t)).dot(J2.inverse()@(r2.cross(t)))
                I_t2=ti.abs(vel_contact.dot(t)/temp)
                I_final=ti.min(I_t1,I_t2)
                vel[i]+=I_final*t/mass[i]
                vel[j]-=I_final*t/mass[j]
                omega[i]+=J1.inverse()@(r1.cross(I_final*t))
                omega[j]-=J2.inverse()@(r2.cross(I_final*t))
        else:
            i=pair_idx1[k]
            j=pair_idx2[k]
            ver1=pair_pos1[k]
            ver2=pair_pos2[k]
            collide_n=orit[k]
            r2=ver2-pos[j]
            R2=Quat.as_matrix_kernel(quat[j])
            J2=R2@inertia[j]@R2.transpose()
            vel[j]-=impulse[k]*collide_n/mass[j]
            omega[j]-=J2.inverse()@(r2.cross(impulse[k]*collide_n))
            if i!=-1:
                r1=ver1-pos[i]
                R1=Quat.as_matrix_kernel(quat[i])
                J1=R1@inertia[i]@R1.transpose()
                vel[i]+=impulse[k]*collide_n/mass[i]
                omega[i]+=J1.inverse()@(r1.cross(impulse[k]*collide_n))

def forward(dt:ti.f32):
    solve_collision(1.0/FPS_LIMIT)
    if dt<=MIN_BINARY_TIME:
        update_position(dt)
        return
    save_state()
    update_position(dt)
    find_penetrate_pair()
    if len_collide_pair[None]==0:
        return
    load_state()
    update_position(0.0)
    forward(dt/2.0)
    forward(dt/2.0)

@ti.kernel
def flatten():
    for i in range(NUM_BLOCKS):
        for j in range(8):
            vertex_pos_flatten[i*8+j]=vertex_pos[i,j]
    for i in range(NUM_STRINGS):
        string_pos_flatten[i*2]=string_pos[i,0]
        string_pos_flatten[i*2+1]=string_pos[i,1]

def render(scene,mesh=True,lines=True):
    flatten()
    if lines:
        scene.lines(vertex_pos_flatten,1,block_line_indices,color=(0.28, 0.68, 0.99))
    if mesh:
        scene.mesh(vertex_pos_flatten,block_mesh_indices,color=(0.68, 0.26, 0.19))
    scene.particles(vertex_pos_flatten,color=(0.28, 0.68, 0.99),radius=0.01)
    scene.lines(string_pos_flatten,1,string_line_indices,color=(1.0, 0.81, 0.89))
    scene.particles(string_pos_flatten,color=(0.96, 0.96, 0.96),radius=0.03)
    
def warmup():
    save_state()
    load_state()
    zero=ti.Vector([0.0,0.0,0.0])
    flatten()
    norm_kernel(zero)
    distance_kernel(zero,zero)
    find_penetrate_pair()
    find_collide_pair()
    query_pair_info(0,0)
    Quat.as_matrix_kernel(quat[0])
    Mat.cross_to_matrix_kernel(zero)
    
def main():
    window=ti.ui.Window("demo",res=(1024,768),vsync=True,fps_limit=FPS_LIMIT)
    canvas=window.get_canvas()
    scene=window.get_scene()
    camera=ti.ui.Camera()
    camera.position(0.0,0.0,20.0)
    camera.lookat(0.0,0.0,0.0)
    camera.up(0.0,1.0,0.0)
    init()
    update_position(0.0)
    warmup()
    dt=1.0/FPS_LIMIT
    last_time=time.perf_counter()
    paused=0
    while window.running:
        now=time.perf_counter()
        dt=now-last_time
        if dt>1/FPS_LIMIT:
            dt=1/FPS_LIMIT
        last_time=now
        camera.track_user_inputs(window,movement_speed=0.03,hold_key=ti.ui.RMB)
        if window.get_event(ti.ui.PRESS):
            if window.event.key==ti.ui.SPACE:
                paused=1-paused
        if not paused:
            update_speed(dt)
            forward(dt)
        scene.set_camera(camera)
        scene.ambient_light((0.6,0.6,0.6))
        scene.point_light(pos=(8.0,8.0,8.0),color=(1.0,1.0,1.0))
        render(scene)
        canvas.scene(scene)
        window.show()
if __name__=="__main__":
    main()