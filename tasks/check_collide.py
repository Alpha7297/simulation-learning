import taichi as ti

vec3=ti.types.vector(3,ti.f32)
EPS=1e-6
MAX_ITERS=32
@ti.func
def norm(a:vec3)->ti.f32:
    return ti.sqrt(a[0]*a[0]+a[1]*a[1]+a[2]*a[2])
@ti.func
def dot(a:vec3,b:vec3)->ti.f32:
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]
@ti.func
def same_dir(a:vec3,b:vec3)->ti.i32:
    res=0
    if dot(a,b)>0.0:
        res=1
    return res
@ti.func
def support(vertex,d:vec3)->vec3:
    best=vertex[0]
    dist=dot(best,d)
    for i in ti.static(range(1,8)):
        v=vertex[i]
        new_dist=dot(v,d)
        if new_dist>dist:
            dist=new_dist
            best=v
    return best
@ti.func
def support_diff(ver1,ver2,d:vec3):
    p1=support(ver1,d)
    p2=support(ver2,-d)
    return p1-p2,p1,p2
@ti.func
def line_case(A:vec3,B:vec3):
    zero=ti.Vector([0.0,0.0,0.0])
    AB=B-A
    AO=-A
    new_A,new_B,new_C,new_D,new_d,new_l,hit=A,zero,zero,zero,AO,1,0
    case_id=0
    if same_dir(AB,AO):
        new_A,new_B,new_C,new_D,new_d,new_l,hit,case_id=A,B,zero,zero,AB.cross(AO).cross(AB),2,0,1
    return new_A,new_B,new_C,new_D,new_d,new_l,hit,case_id
@ti.func
def triangle_case(A:vec3,B:vec3,C:vec3):
    zero=ti.Vector([0.0,0.0,0.0])
    AO=-A
    AB=B-A
    AC=C-A
    ABC=AB.cross(AC)
    new_A,new_B,new_C,new_D,new_d,new_l,hit=A,B,C,zero,ABC,3,0
    case_id=0
    if same_dir(ABC.cross(AC) ,AO):
        if same_dir(AC,AO):
            new_A,new_B,new_C,new_D,new_d,new_l,hit=A,C,zero,zero,AC.cross(AO).cross(AC),2,0
            case_id=1
        else:
            new_A,new_B,new_C,new_D,new_d,new_l,hit,case_id=line_case(A,B)
            case_id+=2
    elif same_dir(AB.cross(ABC),AO):
        new_A,new_B,new_C,new_D,new_d,new_l,hit,case_id=line_case(A,B)
        case_id+=2
    elif not same_dir(ABC,AO):
        new_A,new_B,new_C,new_D,new_d,new_l,hit=A,C,B,zero,-ABC,3,0
        case_id=4
    return new_A,new_B,new_C,new_D,new_d,new_l,hit,case_id
@ti.func
def tetra_case(A:vec3,B:vec3,C:vec3,D:vec3):
    zero=ti.Vector([0.0,0.0,0.0])
    AO=-A
    AB=B-A
    AC=C-A
    AD=D-A
    abc=AB.cross(AC)
    acd=AC.cross(AD)
    adb=AD.cross(AB)
    if dot(abc,AD)>0.0:
        abc=-abc
    if dot(acd,AB)>0.0:
        acd=-acd
    if dot(adb,AC)>0.0:
        adb=-adb
    new_A,new_B,new_C,new_D,new_d,new_l,hit=A,B,C,D,zero,4,1
    case_id=0
    if same_dir(abc,AO):
        new_A,new_B,new_C,new_D,new_d,new_l,hit,case_id=triangle_case(A,B,C)
        case_id+=1
    elif same_dir(acd,AO):
        new_A,new_B,new_C,new_D,new_d,new_l,hit,case_id=triangle_case(A,C,D)
        case_id+=6
    elif same_dir(adb,AO):
        new_A,new_B,new_C,new_D,new_d,new_l,hit,case_id=triangle_case(A,D,B)
        case_id+=11
    return new_A,new_B,new_C,new_D,new_d,new_l,hit,case_id
'''case_id

line:

0返回AB 1返回A

triangle:

0返回ABC，1返回AC，2返回AB，3返回A，4返回ACB

tetra:

0返回ABCD，1返回ABC,2返回AC，3返回AB，4返回A，5返回ACB

6返回ACD，7返回AD，8返回AC，9返回A，10返回ADC

11返回ADB，12返回AD，13返回AB，14返回A，15返回ABD'''

@ti.func
def check_collide_func(ver1,ver2):
    zero=ti.Vector([0.0,0.0,0.0])
    A,B,C,D=zero,zero,zero,zero
    ver1_A,ver2_A=zero,zero
    ver1_B,ver2_B=zero,zero
    ver1_C,ver2_C=zero,zero
    ver1_D,ver2_D=zero,zero
    l=1
    d=ti.Vector([1.0,0.0,0.0])
    A,ver1_A,ver2_A=support_diff(ver1,ver2,d)
    d=-A
    is_collide=0
    if dot(d,d)<=EPS*EPS:
        is_collide=1
    else:
        for _ in range(MAX_ITERS):
            P,ver1_P,ver2_P=support_diff(ver1,ver2,d)
            nearest=A
            if l==2:
                AB=B-A
                den=dot(AB,AB)
                t=0.0
                if den>EPS:
                    t=-dot(A,AB)/den
                    if t<0.0:
                        t=0.0
                    elif t>1.0:
                        t=1.0
                nearest=A+t*AB
            elif l==3:
                AB=B-A
                AC=C-A
                n=AB.cross(AC)
                nn=dot(n,n)
                if nn>EPS:
                    nearest=dot(A,n)/nn*n
            if dot(nearest,nearest)-dot(nearest,P)<EPS:
                break
            if l==1:
                ver1_B,ver2_B=ver1_A,ver2_A
                ver1_A,ver2_A=ver1_P,ver2_P
                A,B,C,D,d,l,temp,case_id=line_case(P,A)
            elif l==2:
                ver1_C,ver2_C=ver1_B,ver2_B
                ver1_B,ver2_B=ver1_A,ver2_A
                ver1_A,ver2_A=ver1_P,ver2_P
                A,B,C,D,d,l,temp,case_id=triangle_case(P,A,B)
                if case_id==1:
                    ver1_B,ver2_B=ver1_C,ver2_C
                if case_id==4:
                    ver1_P,ver2_P=ver1_B,ver2_B
                    ver1_B,ver2_B=ver1_C,ver2_C
                    ver1_C,ver2_C=ver1_P,ver2_P
            else:
                ver1_D,ver2_D=ver1_C,ver2_C
                ver1_C,ver2_C=ver1_B,ver2_B
                ver1_B,ver2_B=ver1_A,ver2_A
                ver1_A,ver2_A=ver1_P,ver2_P
                A,B,C,D,d,l,temp,case_id=tetra_case(P,A,B,C)
                if temp==1:
                    is_collide=1
                    break
                if case_id==2 or case_id==8:
                    ver1_B,ver2_B=ver1_C,ver2_C
                if case_id==5:
                    ver1_P,ver2_P=ver1_B,ver2_B
                    ver1_B,ver2_B=ver1_C,ver2_C
                    ver1_C,ver2_C=ver1_P,ver2_P
                if case_id==6:
                    ver1_B,ver2_B=ver1_C,ver2_C
                    ver1_C,ver2_C=ver1_D,ver2_D
                if case_id==7 or case_id==12:
                    ver1_B,ver2_B=ver1_D,ver2_D
                if case_id==10:
                    ver1_B,ver2_B=ver1_D,ver2_D
                if case_id==11:
                    ver1_C,ver2_C=ver1_B,ver2_B
                    ver1_B,ver2_B=ver1_D,ver2_D
                if case_id==15:
                    ver1_C,ver2_C=ver1_D,ver2_D
            if dot(d,d)<=EPS*EPS:
                is_collide=1
                break
    res=zero
    witness_ver1,witness_ver2=zero,zero
    if not is_collide:
        if l==1:
            res=A
            witness_ver1=ver1_A
            witness_ver2=ver2_A
        elif l==2:
            AB=B-A
            denom=dot(AB,AB)
            t=0.0
            if denom>EPS:
                t=-dot(A,AB)/denom
                if t<0.0:
                    t=0.0
                if t>1.0:
                    t=1.0
            res=A+t*AB
            witness_ver1=ver1_A+t*(ver1_B-ver1_A)
            witness_ver2=ver2_A+t*(ver2_B-ver2_A)
        elif l==3:
            AB=B-A
            AC=C-A
            n=AC.cross(AB)
            n=n/norm(n)
            res=dot(A,n)*n
            AP=res-A
            d00=dot(AB,AB)
            d01=dot(AB,AC)
            d11=dot(AC,AC)
            d20=dot(AP,AB)
            d21=dot(AP,AC)
            denom=d00*d11-d01*d01
            v,w,u=0.0,0.0,0.0
            v=(d11*d20-d01*d21)/denom
            w=(d00*d21-d01*d20)/denom
            u=1.0-v-w
            witness_ver1=u*ver1_A+v*ver1_B+w*ver1_C
            witness_ver2=u*ver2_A+v*ver2_B+w*ver2_C
    return res,witness_ver1,witness_ver2,is_collide
@ti.kernel
def check_collide_kernel(ver1:ti.template(),ver2:ti.template())->(vec3,vec3,vec3,ti.i32):# return zero if collide else dist from A to B
    collide_n,witness_ver1,witness_ver2,is_collide=check_collide_func(ver1,ver2)
    return collide_n,witness_ver1,witness_ver2,is_collide