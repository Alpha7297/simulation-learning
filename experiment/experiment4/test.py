import json
import subprocess
import sys
from pathlib import Path

import numpy as np


ROOT=Path(__file__).resolve().parents[2]
IDP_BETAS=[0,0.1,0.3,0.5,0.7,1.0]
FLIP_STEPS=2000
SPH_STEPS=2000
BODY_RATIO=0.8
GRID_AIR_RATIO=0.5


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


def scatter_to_flip_grid(pos,grid_size,grid_wid,grid_hei,wall_thickness,rho0=None):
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


def body_stats(rho,rho0):
    mask=rho>=BODY_RATIO*rho0
    if not np.any(mask):
        mask=rho>0.0
    rho_e=float(np.mean(rho[mask]))
    err=abs(rho_e-rho0)/rho0*100.0
    return rho_e,err,int(np.count_nonzero(mask))


def run_flip_worker(beta):
    sys.path.insert(0,str(ROOT))
    import FLIP

    FLIP.BETA=float(beta)
    FLIP.SUBSTEPS=1
    FLIP.init()
    sub_dt=FLIP.dt[None]/FLIP.SUBSTEPS
    for _ in range(FLIP_STEPS):
        for _ in range(FLIP.SUBSTEPS):
            FLIP.simulation_substep(sub_dt)
    FLIP.P2G()
    rho0=float(FLIP.rest_rho[None])
    rho=FLIP.grid_rho.to_numpy()
    types=FLIP.grid_type.to_numpy()
    samples=rho[(types==0)&(rho>0.0)]
    rho_e,err,count=body_stats(samples,rho0)
    print(json.dumps({
        "beta":float(beta),
        "rho0":rho0,
        "rho_e":rho_e,
        "err":err,
        "count":count,
    }))


def run_sph_worker():
    sys.path.insert(0,str(ROOT))
    import SPH

    SPH.SUBSTEPS=1
    SPH.init()
    fluid_count=SPH.fluid_num[None]
    init_pos=SPH.particle_pos.to_numpy()[:fluid_count].copy()
    init_rho,_=scatter_to_flip_grid(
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
    init_samples=init_rho[init_mask&(init_rho>0.0)]
    rho0=float(np.mean(init_samples))
    sub_dt=SPH.dt[None]/SPH.SUBSTEPS
    for _ in range(SPH_STEPS):
        for _ in range(SPH.SUBSTEPS):
            SPH.simulation_substep(sub_dt)
    pos=SPH.particle_pos.to_numpy()[:fluid_count]
    rho,types=scatter_to_flip_grid(
        pos,
        SPH.GRID_SIZE,
        SPH.GRID_WID,
        SPH.GRID_HEI,
        SPH.WALL_THICKNESS,
        rho0,
    )
    samples=rho[(types==0)&(rho>0.0)]
    rho_e,err,count=body_stats(samples,rho0)
    print(json.dumps({
        "rho0":rho0,
        "rho_e":rho_e,
        "err":err,
        "count":count,
    }))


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
    print(f"FLIP_STEPS={FLIP_STEPS}, SPH_STEPS={SPH_STEPS}, BODY_RATIO={BODY_RATIO}")
    print("IDP grid")
    print("| beta | rho0 | rho_e | err | body grid samples |")
    print("|---:|---:|---:|---:|---:|")
    for beta in IDP_BETAS:
        row=call_worker("flip",beta)
        print(f"| {row['beta']:.1f} | {row['rho0']:.6f} | {row['rho_e']:.6f} | {row['err']:.3f}% | {row['count']} |")
    row=call_worker("sph")
    print("\nSPH grid")
    print("| rho0 | rho_e | err | body grid samples |")
    print("|---:|---:|---:|---:|")
    print(f"| {row['rho0']:.6f} | {row['rho_e']:.6f} | {row['err']:.3f}% | {row['count']} |")


if __name__=="__main__":
    if len(sys.argv)>1:
        run_worker(sys.argv[1:])
    else:
        main()
