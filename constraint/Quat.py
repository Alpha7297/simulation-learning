import taichi as ti
vec3=ti.types.vector(3,ti.f32)
vec4=ti.types.vector(4,ti.f32)
mat3=ti.types.matrix(3,3,ti.f32)
@ti.func
def mul(q1:vec4,q2:vec4)->vec4:
    return ti.Vector([
        q1[0]*q2[0]-q1[1]*q2[1]-q1[2]*q2[2]-q1[3]*q2[3],
        q1[0]*q2[1]+q1[1]*q2[0]+q1[2]*q2[3]-q1[3]*q2[2],
        q1[0]*q2[2]+q1[2]*q2[0]+q1[3]*q2[1]-q1[1]*q2[3],
        q1[0]*q2[3]+q1[3]*q2[0]+q1[1]*q2[2]-q1[2]*q2[1]
    ])
@ti.func
def norm(q:vec4)->ti.f32:
    return ti.sqrt(q[0]*q[0]+q[1]*q[1]+q[2]*q[2]+q[3]*q[3])
@ti.func
def normalize(q:vec4)->vec4:
    norm_q=norm(q)
    return q/norm_q
@ti.func
def conjugate(q:vec4)->vec4:
    return ti.Vector([q[0],-q[1],-q[2],-q[3]])
@ti.func
def as_matrix(q:vec4)->mat3:
    w,x,y,z=q[0],q[1],q[2],q[3]
    return ti.Matrix([
        [1.0-2.0*(y*y+z*z),2.0*(x*y-w*z),2.0*(x*z+w*y)],
        [2.0*(x*y+w*z),1.0-2.0*(x*x+z*z),2.0*(y*z-w*x)],
        [2.0*(x*z-w*y),2.0*(y*z+w*x),1.0-2.0*(x*x+y*y)]
    ])
    
@ti.func
def rotate(omega:vec3,q:vec4,dt:ti.f32)->vec4:
    omega_quat=ti.Vector([0,omega[0],omega[1],omega[2]])*dt/2.0
    new_quat=q+mul(omega_quat,q)
    return normalize(new_quat)

@ti.kernel
def as_matrix_kernel(q:vec4)->mat3:
    w,x,y,z=q[0],q[1],q[2],q[3]
    return ti.Matrix([
        [1.0-2.0*(y*y+z*z),2.0*(x*y-w*z),2.0*(x*z+w*y)],
        [2.0*(x*y+w*z),1.0-2.0*(x*x+z*z),2.0*(y*z-w*x)],
        [2.0*(x*z-w*y),2.0*(y*z+w*x),1.0-2.0*(x*x+y*y)]
    ])