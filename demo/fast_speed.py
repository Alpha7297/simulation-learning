#展示两个速度极快刚体间的碰撞
import taichi as ti
ti.init(arch=ti.cpu)
import Quat
from check_collide import check_collide_kernel
import time
RESTITUTION=0.9
FRICTION=0.1
MIN_BINARY_TIME=1e-5
FPS_LIMIT=60
MIN_COLLIDE_DIST=1e-2

vec3=ti.types.vector(3,ti.f32)
vec4=ti.types.vector(4,ti.f32)
mat3=ti.types.matrix(3,3,ti.f32)

pos1=ti.Vector.field(3,dtype=ti.f32,shape=())
pos2=ti.Vector.field(3,dtype=ti.f32,shape=())
size1=ti.Vector.field(3,dtype=ti.f32,shape=())
size2=ti.Vector.field(3,dtype=ti.f32,shape=())
quat1=ti.Vector.field(4,dtype=ti.f32,shape=())
quat2=ti.Vector.field(4,dtype=ti.f32,shape=())
vertex1=ti.Vector.field(3,dtype=ti.f32,shape=8)
vertex2=ti.Vector.field(3,dtype=ti.f32,shape=8)
vel1=ti.Vector.field(3,dtype=ti.f32,shape=())
vel2=ti.Vector.field(3,dtype=ti.f32,shape=())
omega1=ti.Vector.field(3,dtype=ti.f32,shape=())
omega2=ti.Vector.field(3,dtype=ti.f32,shape=())
inertia1=ti.Matrix.field(3,3,dtype=ti.f32,shape=())
inertia2=ti.Matrix.field(3,3,dtype=ti.f32,shape=())
mass1=ti.field(dtype=ti.f32,shape=())
mass2=ti.field(dtype=ti.f32,shape=())
grativity=ti.Vector.field(3,dtype=ti.f32,shape=())

meshes1=ti.field(dtype=ti.i32,shape=36)
meshes2=ti.field(dtype=ti.i32,shape=36)
line1=ti.field(dtype=ti.i32,shape=24)
line2=ti.field(dtype=ti.i32,shape=24)

dt=ti.field(dtype=ti.f32,shape=())

cache_pos1=ti.Vector.field(3,dtype=ti.f32,shape=())
cache_pos2=ti.Vector.field(3,dtype=ti.f32,shape=())
cache_quat1=ti.Vector.field(4,dtype=ti.f32,shape=())
cache_quat2=ti.Vector.field(4,dtype=ti.f32,shape=())
cache_vel1=ti.Vector.field(3,dtype=ti.f32,shape=())
cache_vel2=ti.Vector.field(3,dtype=ti.f32,shape=())
cache_omega1=ti.Vector.field(3,dtype=ti.f32,shape=())
cache_omega2=ti.Vector.field(3,dtype=ti.f32,shape=())

dx=(-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0)
dy=(-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0)
dz=(-1.0,-1.0,-1.0,-1.0,1.0,1.0,1.0,1.0)
@ti.kernel
def init():
    pos1[None]=ti.Vector([-200,0,0])
    pos2[None]=ti.Vector([200.1,0.2,0.2])
    size1[None]=ti.Vector([1,1,1])
    size2[None]=ti.Vector([1.1,1.1,1.1])
    quat1[None]=ti.Vector([1.0,0.0,0.0,0.0])
    quat2[None]=ti.Vector([1.0,0.0,0.0,0.0])
    mass1[None]=1.0
    mass2[None]=2.0
    omega1[None]=ti.Vector([0.0,3.0,3.0])
    omega2[None]=ti.Vector([0.0,2.0,5.0])
    #极快的速度
    vel1[None]=ti.Vector([200.0,0.0,0.0])
    vel2[None]=ti.Vector([-200.0,0.0,0.0])
    grativity[None]=ti.Vector([0.0,0.0,0.0])
    sx1,sy1,sz1=size1[None][0],size1[None][1],size1[None][2]
    sx2,sy2,sz2=size2[None][0],size2[None][1],size2[None][2]
    m1=mass1[None]
    m2=mass2[None]
    dt[None]=0.01
    inertia1[None]=ti.Matrix([
        [m1*(sy1*sy1+sz1*sz1)/3.0,0.0,0.0],
        [0.0,m1*(sx1*sx1+sz1*sz1)/3.0,0.0],
        [0.0,0.0,m1*(sx1*sx1+sy1*sy1)/3.0]
    ])
    inertia2[None]=ti.Matrix([
        [m2*(sy2*sy2+sz2*sz2)/3.0,0.0,0.0],
        [0.0,m2*(sx2*sx2+sz2*sz2)/3.0,0.0],
        [0.0,0.0,m2*(sx2*sx2+sy2*sy2)/3.0]
    ])
    meshes1[0]=0;meshes1[1]=1;meshes1[2]=2
    meshes1[3]=0;meshes1[4]=2;meshes1[5]=3
    meshes1[6]=4;meshes1[7]=7;meshes1[8]=6
    meshes1[9]=4;meshes1[10]=6;meshes1[11]=5
    meshes1[12]=0;meshes1[13]=4;meshes1[14]=5
    meshes1[15]=0;meshes1[16]=5;meshes1[17]=1
    meshes1[18]=3;meshes1[19]=2;meshes1[20]=6
    meshes1[21]=3;meshes1[22]=6;meshes1[23]=7
    meshes1[24]=0;meshes1[25]=3;meshes1[26]=7
    meshes1[27]=0;meshes1[28]=7;meshes1[29]=4
    meshes1[30]=1;meshes1[31]=5;meshes1[32]=6
    meshes1[33]=1;meshes1[34]=6;meshes1[35]=2
    line1[0]=0;line1[1]=1
    line1[2]=1;line1[3]=2
    line1[4]=2;line1[5]=3
    line1[6]=3;line1[7]=0
    line1[8]=4;line1[9]=5
    line1[10]=5;line1[11]=6
    line1[12]=6;line1[13]=7
    line1[14]=7;line1[15]=4
    line1[16]=0;line1[17]=4
    line1[18]=1;line1[19]=5
    line1[20]=2;line1[21]=6
    line1[22]=3;line1[23]=7
    for i in range(36):
        meshes2[i]=meshes1[i]
    for i in range(24):
        line2[i]=line1[i]

@ti.kernel
def save_state():
    cache_pos1[None]=pos1[None]
    cache_pos2[None]=pos2[None]
    cache_quat1[None]=quat1[None]
    cache_quat2[None]=quat2[None]
    cache_vel1[None]=vel1[None]
    cache_vel2[None]=vel2[None]
    cache_omega1[None]=omega1[None]
    cache_omega2[None]=omega2[None]
@ti.kernel
def load_state():
    pos1[None]=cache_pos1[None]
    pos2[None]=cache_pos2[None]
    quat1[None]=cache_quat1[None]
    quat2[None]=cache_quat2[None]
    vel1[None]=cache_vel1[None]
    vel2[None]=cache_vel2[None]
    omega1[None]=cache_omega1[None]
    omega2[None]=cache_omega2[None]
@ti.func
def norm(a:vec3):
    return ti.sqrt(a[0]*a[0]+a[1]*a[1]+a[2]*a[2])
@ti.kernel
def norm_kernel(a:vec3)->ti.f32:
    return norm(a)

@ti.kernel
def update_vertex():
    matrix1=Quat.as_matrix(quat1[None])
    matrix2=Quat.as_matrix(quat2[None])
    for i in ti.static(range(8)):
        relative_pos=ti.Vector([dx[i],dy[i],dz[i]])
        relative_pos=size1[None]*relative_pos
        world_pos=pos1[None]+matrix1@relative_pos
        vertex1[i]=world_pos
        relative_pos=ti.Vector([dx[i],dy[i],dz[i]])
        relative_pos=size2[None]*relative_pos
        world_pos=pos2[None]+matrix2@relative_pos
        vertex2[i]=world_pos

@ti.kernel
def update_position(delta_t:ti.f32):
    pos1[None]=pos1[None]+vel1[None]*delta_t
    pos2[None]=pos2[None]+vel2[None]*delta_t
    
    quat1[None]=Quat.rotate(omega1[None],quat1[None],delta_t)
    quat2[None]=Quat.rotate(omega2[None],quat2[None],delta_t)
    #update omega
    matrix1=Quat.as_matrix(quat1[None])
    omega1_hat=matrix1.transpose()@omega1[None]
    L1=inertia1[None]@omega1_hat
    new_omega1_hat=omega1_hat+inertia1[None].inverse()@L1.cross(omega1_hat)*delta_t
    omega1[None]=matrix1@new_omega1_hat
    
    matrix2=Quat.as_matrix(quat2[None])
    omega2_hat=matrix2.transpose()@omega2[None]
    L2=inertia2[None]@omega2_hat
    new_omega2_hat=omega2_hat+inertia2[None].inverse()@L2.cross(omega2_hat)*delta_t
    omega2[None]=matrix2@new_omega2_hat
    
    vel1[None]=vel1[None]+grativity[None]*delta_t
    vel2[None]=vel2[None]+grativity[None]*delta_t
    


@ti.kernel
def solve_contact_kernel(contact_point:vec3,n:vec3,e:ti.f32,friction:ti.f32):
    if e>0:
        r1=contact_point-pos1[None]
        r2=contact_point-pos2[None]
        matrix1=Quat.as_matrix(quat1[None])
        matrix2=Quat.as_matrix(quat2[None])
        I1=matrix1@inertia1[None]@matrix1.transpose()
        I2=matrix2@inertia2[None]@matrix2.transpose()
        temp1=(1+e)*n.dot(vel1[None]-vel2[None]+omega1[None].cross(r1)-omega2[None].cross(r2))
        temp2=1/mass1[None]+1/mass2[None]+(r1.cross(n)).dot(I1.inverse()@(r1.cross(n)))+(r2.cross(n)).dot(I2.inverse()@(r2.cross(n)))
        I_n=temp1/temp2
        I_t1=friction*I_n
        J1=-n*temp1/temp2
        J2=n*temp1/temp2
        vel1[None]=vel1[None]+J1/mass1[None]
        vel2[None]=vel2[None]+J2/mass2[None]
        omega1[None]=omega1[None]+(matrix1@inertia1[None]@matrix1.transpose()).inverse()@r1.cross(J1)
        omega2[None]=omega2[None]+(matrix2@inertia2[None]@matrix2.transpose()).inverse()@r2.cross(J2)
        vel_t_ver1=vel1[None]+omega1[None].cross(r1)
        vel_t_ver2=vel2[None]+omega2[None].cross(r2)
        delta_v_t=vel_t_ver1-vel_t_ver2-(vel_t_ver1-vel_t_ver2).dot(n)*n
        t=delta_v_t/norm(delta_v_t)
        temp2=1/mass1[None]+1/mass2[None]+(r1.cross(t)).dot(I1.inverse()@(r1.cross(t)))+(r2.cross(t)).dot(I2.inverse()@(r2.cross(t)))
        I_t2=delta_v_t/temp2
        I_t=ti.min(ti.abs(I_t1),ti.abs(I_t2))
        J1=-t*I_t
        J2=t*I_t
        vel1[None]=vel1[None]+J1/mass1[None]
        vel2[None]=vel2[None]+J2/mass2[None]
        omega1[None]=omega1[None]+(matrix1@inertia1[None]@matrix1.transpose()).inverse()@r1.cross(J1)
        omega2[None]=omega2[None]+(matrix2@inertia2[None]@matrix2.transpose()).inverse()@r2.cross(J2)
@ti.kernel
def distance_kernel()->ti.f32:
    p=pos1[None]-pos2[None]
    return ti.sqrt(p[0]*p[0]+p[1]*p[1]+p[2]*p[2])
@ti.kernel
def check_vel(point1:vec3,point2:vec3)->ti.i32:
    vel_ver1=vel1[None]+omega1[None].cross(point1-pos1[None])
    vel_ver2=vel2[None]+omega2[None].cross(point2-pos2[None])
    n=point1-point2
    res=0
    if vel_ver1.dot(n)<0 or vel_ver2.dot(n)>0:
        res=1
    return res
def forward(delta_time:ti.f32):
    if delta_time>MIN_BINARY_TIME:
        collide_n,witness_ver1,witness_ver2,is_collide=check_collide_kernel(vertex1,vertex2)
        #print(f"{witness_ver1} {witness_ver2} {collide_n} {is_collide}")
        dist=norm_kernel(witness_ver1-witness_ver2)
        collide_n=(witness_ver1-witness_ver2)/dist
        centre_distance=distance_kernel()
        if dist<MIN_COLLIDE_DIST and centre_distance<ti.sqrt(3)*(size1[None].max()+size2[None].max()):
            if check_vel(witness_ver1,witness_ver2):
                contact_point=(witness_ver1+witness_ver2)/2.0
                solve_contact_kernel(contact_point,collide_n,RESTITUTION,FRICTION)
        save_state()
        update_position(delta_time)
        update_vertex()
        collide_n,witness_ver1,witness_ver2,is_collide=check_collide_kernel(vertex1,vertex2)
        if is_collide:
            load_state()
            update_vertex()
            forward(delta_time/2.0)
            forward(delta_time/2.0)
    else:
        update_position(delta_time)
        update_vertex()

@ti.func
def rand(max=1.0)->ti.f32:
    return ti.random()*max

        
def render(scene,meshes=True,lines=True):
    if lines:
        scene.lines(vertex1,1,line1,color=(0.28, 0.68, 0.99))
        scene.lines(vertex2,1,line2,color=(0.28, 0.68, 0.99))
    if meshes:
        scene.mesh(vertex1,meshes1,color=(0.68, 0.26, 0.19))
        scene.mesh(vertex2,meshes2,color=(0.68, 0.26, 0.19))
    scene.particles(vertex1,color=(0.28, 0.68, 0.99),radius=0.01)
    scene.particles(vertex2,color=(0.28, 0.68, 0.99),radius=0.01)

def main():
    window=ti.ui.Window("fast_collide",res=(1024,768),vsync=True,fps_limit=FPS_LIMIT)
    canvas=window.get_canvas()
    scene=window.get_scene()
    camera=ti.ui.Camera()
    camera.position(8.0,6.0,8.0)
    camera.lookat(0.0,0.0,0.0)
    camera.up(0.0,1.0,0.0)
    init()
    update_vertex()
    save_state()
    load_state()
    zero=ti.Vector([0.0,0.0,0.0])
    solve_contact_kernel(zero,zero,-1,FRICTION)
    last_time=time.perf_counter()
    while window.running:
        now=time.perf_counter()
        dt[None]=now-last_time
        if dt[None]>1/FPS_LIMIT:
            dt[None]=1/FPS_LIMIT
        last_time=now
        camera.track_user_inputs(window,movement_speed=0.03,hold_key=ti.ui.RMB)
        forward(dt[None])
        scene.set_camera(camera)
        scene.ambient_light((0.6,0.6,0.6))
        scene.point_light(pos=(8.0,8.0,8.0),color=(1.0,1.0,1.0))
        render(scene,meshes=True,lines=True)
        canvas.scene(scene)
        window.show()
if __name__=="__main__":
    main()