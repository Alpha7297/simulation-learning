import numpy as np


TWO_PI=2.0*np.pi
EPS=1e-12

GRIDS=[8,16,32,64,128]
FREQUENCIES=[1,2,4]
PARTICLES_PER_GRID=4


def kernel_B1(r):
    r=abs(r)
    if r>=1.0:
        return 0.0
    return 1.0-r


def kernel_B2(r):
    r=abs(r)
    if r<0.5:
        return 0.75-r*r
    if r<1.5:
        return 0.5*(1.5-r)*(1.5-r)
    return 0.0


KERNELS={
    "B1":(kernel_B1,1),
    "B2":(kernel_B2,2),
}


def velocity(x,k):
    return np.sin(TWO_PI*k*x)


def periodic_delta(dx):
    return (dx+0.5)%1.0-0.5


def make_particles(n,ppg):
    offsets=(np.arange(ppg)+0.5)/ppg
    pos=[]
    for i in range(n):
        for off in offsets:
            pos.append((i+off)/n)
    return np.array(pos,dtype=np.float64)


def grid_positions(n):
    return np.arange(n,dtype=np.float64)/n


def make_grid_delta_u(n,k):
    xg=grid_positions(n)
    return velocity(xg,k)


def g2p_delta_u(pos,delta_u,n,kernel,support,weighted):
    h=1.0/n
    out=np.zeros(len(pos),dtype=np.float64)

    for p,xp in enumerate(pos):
        base=int(np.floor(xp*n))
        value=0.0
        weight_sum=0.0

        for di in range(-support,support+1):
            i=(base+di)%n
            xg=i/n
            r=periodic_delta(xg-xp)/h
            w=kernel(r)

            value+=w*delta_u[i]
            weight_sum+=w

        if weighted:
            if weight_sum>EPS:
                out[p]=value/weight_sum
            else:
                out[p]=0.0
        else:
            out[p]=value

    return out


def error_stats(reference,actual):
    err=actual-reference
    l1=np.mean(np.abs(err))
    l2=np.sqrt(np.mean(err*err))
    return l1,l2


def run_case(n,k,kernel_name,weighted):
    kernel,support=KERNELS[kernel_name]

    pos=make_particles(n,PARTICLES_PER_GRID)

    v0=velocity(pos,k)

    delta_u_grid=make_grid_delta_u(n,k)

    delta_u_particle=g2p_delta_u(
        pos,
        delta_u_grid,
        n,
        kernel,
        support,
        weighted
    )

    delta_u_exact=velocity(pos,k)

    v_new=v0+delta_u_particle
    v_exact=v0+delta_u_exact

    return error_stats(v_exact,v_new)


def print_table(title,kernel_name,weighted):
    print(f"\n{title}")
    print("| grid | k | L1 | L2 |")
    print("|---:|---:|---:|---:|")

    for k in FREQUENCIES:
        for n in GRIDS:
            l1,l2=run_case(n,k,kernel_name,weighted)
            print(f"| {n} | {k} | {100*l1:.6f}% | {100*l2:.6f}% |")


def main():
    print("Experiment 3: FLIP increment G2P error")
    print("delta_u(x)=sin(2*pi*k*x)")
    print("v_new=v0+G2P(delta_u_grid)")
    print("v_exact=v0+delta_u(particle_pos)")

    print_table("B1 weighted",kernel_name="B1",weighted=True)
    print_table("B2 weighted",kernel_name="B2",weighted=True)
    print_table("B1 unweighted",kernel_name="B1",weighted=False)
    print_table("B2 unweighted",kernel_name="B2",weighted=False)


if __name__=="__main__":
    main()