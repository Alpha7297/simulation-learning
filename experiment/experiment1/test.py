import numpy as np
N=997
np.array(range(1))/N
def f(x):
    return np.sin(8*np.pi*x)

def W(x):
    x=abs(x)
    if x>1:
        return 0
    return 1-x
    if x>1.5:
        return 0
    if x>0.5:
        return 0.5*(1.5-x)*(1.5-x)
    return 0.75-x*x

def calculate(M):
    x=np.linspace(0,1,M,endpoint=False)
    y=f(x)
    h=1/float(M)
    avg=0
    avg2=0
    cnt=0
    for i in range(0,N):
        currx=float(i)/float(N)
        idx=int(currx*M)
        exp=0
        weight=0
        for j in range(-1,2):
            if j+idx<0 or j+idx>=M:
                continue
            xx=x[j+idx]
            exp+=W((xx-currx)/h)*f(xx)
            weight+=W((xx-currx)/h)
        #exp/=weight
        avg+=np.abs(exp-f(currx))
        avg2+=np.abs(exp-f(currx))**2
        cnt+=1
    avg/=cnt
    avg2/=cnt
    print(f"{M} particles, L1={avg}, L2={np.sqrt(avg2)}")

for i in range(10,200,10):
    calculate(i)