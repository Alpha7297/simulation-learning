import taichi as ti
vec3=ti.types.vector(3,ti.f32)
vec4=ti.types.vector(4,ti.f32)
mat3=ti.types.matrix(3,3,ti.f32)
@ti.func
def cross_to_matrix(r:vec3)->mat3:
    x,y,z=r[0],r[1],r[2]
    return ti.Matrix([
        [0,-z,y],[z,0,-x],[-y,x,0]
    ])
    
@ti.kernel
def cross_to_matrix_kernel(r:vec3)->mat3:
    x,y,z=r[0],r[1],r[2]
    return ti.Matrix([
        [0,-z,y],[z,0,-x],[-y,x,0]
    ])
