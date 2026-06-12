import json
import subprocess
import sys
from pathlib import Path

import numpy as np


ROOT=Path(__file__).resolve().parents[2]
STEPS=[10,100,500,1000]
IDP_BETAS=[0.0,0.3,0.5,1.0]
GRID_AIR_RATIO=0.5
EPS=1e-8


def bspline(r):
    r=abs(r)
    if r<0.5:
        return 0.75-r*r
    if r<1.5:
        return 0.5*(1.5-r)**2
    return 0.0


def flip_solid_types(grid_wid,grid_hei,wall_thickness):
    types=np.ones(grid_wid*grid_hei,dtype=np.int32)
    for x in range(grid_wid):
        for y in range(grid_hei):
            idx=x*grid_hei+y
            if x<wall_thickness or y<wall_thickness or x>=grid_wid-wall_thickness or y>=grid_hei-wall_thickness:
                types[idx]=2
    return types


def initial_liquid_mask(grid_wid,grid_hei,wall_thickness,init_wid,init_hei):
    types=flip_solid_types(grid_wid,grid_hei,wall_thickness)
    start_x=(grid_wid-init_wid)//2
    start_y=(grid_hei-init_hei)//2
    for x in range(init_wid):
        for y in range(init_hei):
            cell_x=start_x+x
            cell_y=start_y+y
            idx=cell_x*grid_hei+cell_y
            if types[idx]!=2:
                types[idx]=0
    return types==0


def scatter_density(pos,grid_size,grid_wid,grid_hei,wall_thickness,rho0=None):
    rho=np.zeros(grid_wid*grid_hei,dtype=np.float32)
    types=flip_solid_types(grid_wid,grid_hei,wall_thickness)
    for p in pos:
        ix=int(p[0]//grid_size)
        iy=int(p[1]//grid_size)
        if ix<0 or iy<0 or ix>=grid_wid or iy>=grid_hei:
            continue
        idx=ix*grid_hei+iy
        if types[idx]==2:
            continue
        for dx in range(-1,2):
            nx=ix+dx
            if nx<0 or nx>=grid_wid:
                continue
            for dy in range(-1,2):
                ny=iy+dy
                if ny<0 or ny>=grid_hei:
                    continue
                idxx=nx*grid_hei+ny
                if types[idxx]==2:
                    continue
                cx=(nx+0.5)*grid_size
                cy=(ny+0.5)*grid_size
                rx=(p[0]-cx)/grid_size
                ry=(p[1]-cy)/grid_size
                rho[idxx]+=bspline(rx)*bspline(ry)
    if rho0 is not None:
        for i in range(grid_wid*grid_hei):
            if types[i]!=2 and rho[i]>GRID_AIR_RATIO*rho0:
                types[i]=0
        for p in pos:
            ix=int(p[0]//grid_size)
            iy=int(p[1]//grid_size)
            if ix<0 or iy<0 or ix>=grid_wid or iy>=grid_hei:
                continue
            idx=ix*grid_hei+iy
            if types[idx]!=2:
                types[idx]=0
    return rho,types


def valid_horizontal_face(types,x,y,grid_wid,grid_hei):
    if x<0 or x+1>=grid_wid or y<0 or y>=grid_hei:
        return False
    left=x*grid_hei+y
    right=(x+1)*grid_hei+y
    return types[left]!=2 and types[right]!=2 and (types[left]==0 or types[right]==0)


def valid_vertical_face(types,x,y,grid_wid,grid_hei):
    if x<0 or x>=grid_wid or y<0 or y+1>=grid_hei:
        return False
    top=x*grid_hei+y
    bottom=x*grid_hei+y+1
    return types[top]!=2 and types[bottom]!=2 and (types[top]==0 or types[bottom]==0)


def scatter_velocity(pos,vel,types,grid_size,grid_wid,grid_hei):
    h=np.zeros(grid_wid*grid_hei,dtype=np.float32)
    v=np.zeros(grid_wid*grid_hei,dtype=np.float32)
    hc=np.zeros(grid_wid*grid_hei,dtype=np.float32)
    vc=np.zeros(grid_wid*grid_hei,dtype=np.float32)
    for p,pvel in zip(pos,vel):
        base_x=int(np.floor(p[0]/grid_size))-1
        base_y=int(np.floor(p[1]/grid_size-0.5))
        for dx in range(2):
            for dy in range(2):
                cx=base_x+dx
                cy=base_y+dy
                if valid_horizontal_face(types,cx,cy,grid_wid,grid_hei):
                    idx=cx*grid_hei+cy
                    fx=(cx+1.0)*grid_size
                    fy=(cy+0.5)*grid_size
                    w=bspline((p[0]-fx)/grid_size)*bspline((p[1]-fy)/grid_size)
                    h[idx]+=w*pvel[0]
                    hc[idx]+=w
        base_x=int(np.floor(p[0]/grid_size-0.5))
        base_y=int(np.floor(p[1]/grid_size))-1
        for dx in range(2):
            for dy in range(2):
                cx=base_x+dx
                cy=base_y+dy
                if valid_vertical_face(types,cx,cy,grid_wid,grid_hei):
                    idx=cx*grid_hei+cy
                    fx=(cx+0.5)*grid_size
                    fy=(cy+1.0)*grid_size
                    w=bspline((p[0]-fx)/grid_size)*bspline((p[1]-fy)/grid_size)
                    v[idx]+=w*pvel[1]
                    vc[idx]+=w
    mask=hc>EPS
    h[mask]/=hc[mask]
    mask=vc>EPS
    v[mask]/=vc[mask]
    return h,v


def div_stats(types,hvel,vvel,grid_size,grid_hei,target=None):
    divs=[]
    targets=[]
    for i in np.flatnonzero(types==0):
        x=i//grid_hei
        y=i%grid_hei
        if x<=0 or y<=0:
            continue
        div=(hvel[i]+vvel[i]-hvel[i-grid_hei]-vvel[i-1])/grid_size
        divs.append(div)
        if target is None:
            targets.append(0.0)
        else:
            targets.append(target(i,div))
    divs=np.asarray(divs,dtype=np.float64)
    targets=np.asarray(targets,dtype=np.float64)
    if divs.size==0:
        return {"l1":float("nan"),"l2":float("nan"),"count":0}
    return {
        "l1":float(np.mean(np.abs(divs))),
        "l2":float(np.mean(np.abs(divs-targets))),
        "count":int(divs.size),
    }


def flip_stats(FLIP,dt_value):
    types=FLIP.grid_type.to_numpy()
    rho=FLIP.grid_rho.to_numpy()
    hvel=FLIP.horizontal_vel.to_numpy()
    vvel=FLIP.vertical_vel.to_numpy()
    rho0=float(FLIP.rest_rho[None])
    beta=float(FLIP.BETA)
    grid_hei=FLIP.GRID_HEI
    grid_size=FLIP.GRID_SIZE
    def target(i,div):
        if rho0<=EPS:
            return 0.0
        rel=abs(float(rho[i])-rho0)/rho0
        if rel<0.05 or rho[i]>rho0:
            return beta*(float(rho[i])-rho0)/(rho0*dt_value)
        return 0.0
    return div_stats(types,hvel,vvel,grid_size,grid_hei,target)


def run_flip_worker(beta):
    sys.path.insert(0,str(ROOT))
    import FLIP

    FLIP.BETA=float(beta)
    FLIP.SUBSTEPS=1
    FLIP.init()
    sub_dt=FLIP.dt[None]/FLIP.SUBSTEPS
    rows=[]
    max_step=max(STEPS)
    for step in range(1,max_step+1):
        FLIP.P2G()
        FLIP.vel_without_pressure(sub_dt)
        FLIP.solve_pressure(sub_dt)
        FLIP.update_vel(sub_dt)
        if step in STEPS:
            row=flip_stats(FLIP,sub_dt)
            row["step"]=step
            rows.append(row)
        FLIP.G2P()
        FLIP.update_pos(sub_dt)
    print(json.dumps({"method":"IDP","beta":float(beta),"rows":rows}))


def run_sph_worker():
    sys.path.insert(0,str(ROOT))
    import SPH

    SPH.SUBSTEPS=1
    SPH.init()
    fluid_count=SPH.fluid_num[None]
    init_pos=SPH.particle_pos.to_numpy()[:fluid_count].copy()
    init_rho,_=scatter_density(
        init_pos,
        SPH.GRID_SIZE,
        SPH.GRID_WID,
        SPH.GRID_HEI,
        SPH.WALL_THICKNESS,
    )
    init_mask=initial_liquid_mask(
        SPH.GRID_WID,
        SPH.GRID_HEI,
        SPH.WALL_THICKNESS,
        SPH.INIT_LIQUID_WID,
        SPH.INIT_LIQUID_HEI,
    )
    rho0=float(np.mean(init_rho[init_mask&(init_rho>0.0)]))
    sub_dt=SPH.dt[None]/SPH.SUBSTEPS
    rows=[]
    max_step=max(STEPS)
    for step in range(1,max_step+1):
        SPH.simulation_substep(sub_dt)
        if step in STEPS:
            pos=SPH.particle_pos.to_numpy()[:fluid_count]
            vel=SPH.particle_vel.to_numpy()[:fluid_count]
            rho,types=scatter_density(
                pos,
                SPH.GRID_SIZE,
                SPH.GRID_WID,
                SPH.GRID_HEI,
                SPH.WALL_THICKNESS,
                rho0,
            )
            hvel,vvel=scatter_velocity(pos,vel,types,SPH.GRID_SIZE,SPH.GRID_WID,SPH.GRID_HEI)
            row=div_stats(types,hvel,vvel,SPH.GRID_SIZE,SPH.GRID_HEI)
            row["step"]=step
            rows.append(row)
    print(json.dumps({"method":"SPH","rows":rows}))


def run_worker(args):
    if args[0]=="flip":
        run_flip_worker(float(args[1]))
    elif args[0]=="sph":
        run_sph_worker()
    else:
        raise ValueError(args[0])


def call_worker(*args):
    proc=subprocess.run(
        [sys.executable,__file__,*map(str,args)],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    for line in reversed(proc.stdout.splitlines()):
        line=line.strip()
        if line.startswith("{"):
            return json.loads(line)
    raise RuntimeError(proc.stdout+proc.stderr)


def main():
    print(f"STEPS={STEPS}, IDP_BETAS={IDP_BETAS}")
    print("IDP")
    print("| beta | step | L1 | L2 | samples |")
    print("|---:|---:|---:|---:|---:|")
    for beta in IDP_BETAS:
        result=call_worker("flip",beta)
        for row in result["rows"]:
            print(f"| {result['beta']:.3f} | {row['step']} | {row['l1']:.6e} | {row['l2']:.6e} | {row['count']} |")
    result=call_worker("sph")
    print("\nSPH")
    print("| step | L1 | L2 | samples |")
    print("|---:|---:|---:|---:|")
    for row in result["rows"]:
        print(f"| {row['step']} | {row['l1']:.6e} | {row['l2']:.6e} | {row['count']} |")


if __name__=="__main__":
    if len(sys.argv)>1:
        run_worker(sys.argv[1:])
    else:
        main()
