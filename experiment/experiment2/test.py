import numpy as np

TWO_PI=2.0*np.pi
GRIDS=[8,16,32]
PARTICLES_PER_GRID=4
FREQUENCIES=[1,2,4]
EPS=1e-12


def kernel_B1(r):
    a=abs(r)
    if a>=1.0:
        return 0.0
    return 1.0-a


def kernel_B2(r):
    a=abs(r)
    if a<0.5:
        return 0.75-a*a
    if a<1.5:
        return 0.5*(1.5-a)*(1.5-a)
    return 0.0


KERNELS={
    "B1":(kernel_B1,1,"B_1"),
    "B2":(kernel_B2,2,"B_2"),
}

CASES=[
    ("B1",True,"加权平均"),
    ("B2",True,"加权平均"),
    ("B1",False,"不加权求和"),
    ("B2",False,"不加权求和"),
]


def velocity(x,k):
    return np.sin(TWO_PI*k*x)


def make_particles(n,ppg):
    offsets=(np.arange(ppg)+0.5)/ppg
    pts=[]
    for i in range(n):
        for offset in offsets:
            pts.append((i+offset)/n)
    return np.array(pts,dtype=np.float64)


def grid_pos(i,n):
    return (i+0.5)/n


def neighbor_range(x,n,support):
    base=int(np.floor(x*n))
    return range(base-support,base+support+1)


def p2g(pos,vel,n,kernel,support,weighted):
    h=1.0/n
    grid=np.zeros(n,dtype=np.float64)
    weight_sum=np.zeros(n,dtype=np.float64)
    particle_volume=1.0/PARTICLES_PER_GRID

    for p in range(len(pos)):
        x=pos[p]
        for i in neighbor_range(x,n,support):
            if i<0 or i>=n:
                continue
            r=(grid_pos(i,n)-x)/h
            w=kernel(r)
            if w<=0.0:
                continue
            if weighted:
                grid[i]+=w*vel[p]
            else:
                grid[i]+=particle_volume*w*vel[p]
            weight_sum[i]+=w

    if weighted:
        grid=np.divide(grid,weight_sum,out=np.zeros_like(grid),where=weight_sum>EPS)
    return grid


def g2p_pic(pos,grid,n,kernel,support,weighted):
    h=1.0/n
    out=np.zeros(len(pos),dtype=np.float64)
    weight_sum=np.zeros(len(pos),dtype=np.float64)

    for p in range(len(pos)):
        x=pos[p]
        for i in neighbor_range(x,n,support):
            if i<0 or i>=n:
                continue
            r=(grid_pos(i,n)-x)/h
            w=kernel(r)
            if w<=0.0:
                continue
            out[p]+=w*grid[i]
            weight_sum[p]+=w

    if weighted:
        out=np.divide(out,weight_sum,out=np.zeros_like(out),where=weight_sum>EPS)
    return out


def error_stats(reference,actual):
    err=actual-reference
    l1=np.mean(np.abs(err))
    l2=np.sqrt(np.mean(err*err))
    return l1,l2


def run_case(n,k,kernel_name,weighted):
    kernel,support,_=KERNELS[kernel_name]
    pos=make_particles(n,PARTICLES_PER_GRID)
    vel0=velocity(pos,k)
    grid=p2g(pos,vel0,n,kernel,support,weighted)
    vel1=g2p_pic(pos,grid,n,kernel,support,weighted)
    return error_stats(vel0,vel1)


def fmt_percent(x):
    return f"{100.0*x:.2f}%"


def print_case(kernel_name,weighted,mode):
    _,_,label=KERNELS[kernel_name]
    print(f"\n对于${label}$ {mode}：")
    print("| grid | $k$ | 总粒子数 | $L_1$ | $L_2$ |")
    print("|---:|---:|---:|---:|---:|")
    for k in FREQUENCIES:
        for n in GRIDS:
            l1,l2=run_case(n,k,kernel_name,weighted)
            print(f"| {n} | {k} | {n*PARTICLES_PER_GRID} | {fmt_percent(l1)} | {fmt_percent(l2)} |")


def main():
    print("进行一轮P2G和G2P")
    print("速度场：$f(x)=\\sin(2\\pi kx)$，范围$[0,1]$，每个grid放4个粒子。")
    print("误差：$L_1=\\frac{1}{N}\\sum_i |v_{new,i}-v_{0,i}|$，$L_2=\\sqrt{\\frac{1}{N}\\sum_i (v_{new,i}-v_{0,i})^2}$。")
    print("不加权求和不使用局部weight_sum归一化；P2G中乘以粒子体积1/PARTICLES_PER_GRID以保持常数场量纲。")
    for kernel_name,weighted,mode in CASES:
        print_case(kernel_name,weighted,mode)


if __name__=="__main__":
    main()
