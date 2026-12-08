from itertools import product
import numpy as np
from scipy.optimize import linprog
from sys import argv


def solve(n,pi,width,rho=.6,cap=0):
    # polytope defined by mean and difference or capped coordinates
    A=np.array([[pi,1-pi],[1/width,-1/width]])
    if cap:
        A=np.vstack((A,[1/cap,0],[0,1/cap]))
    A=np.vstack((A,-A))
    verts=[]
    for l in range(len(A)):
        for r in range(l):
            m=A[[l,r]]
            if abs(np.linalg.det(m))<1e-6: continue
            v=np.linalg.solve(m,[1.,1.])
            if max(A@v)<=1+1e-7: verts.append(v)
    states=[(j,x,(x>>(n-1))&1) for j in [0,1] for x in range(1<<n) if not (x&(x>>1)) and not(j and x&1)]
    # state zero = free, state one = prior occupied.
    eq=np.array([[j==i for j,x,k in states] for i in [0,1]],dtype=float)
    ub=[];bd=[]
    for s in range(1<<n):
        sig=np.array([(-1)**((x&s).bit_count()) for j,x,k in states])
        for v in verts:
            vv=np.array([v[k] for j,x,k in states])
            for a in A[:len(A)//2]:
                lhs=sig*vv*np.array([a[j] for j,x,k in states])
                ub.extend([lhs,-lhs]);bd.extend([rho**s.bit_count()]*2)
    res=linprog(np.zeros(len(states)),A_ub=ub,b_ub=bd,A_eq=eq,b_eq=[1,1])
    if res.success:return list(zip(states,res.x))

if __name__=='__main__':
    for n in map(int,argv[1:]):
        for pi in [.75,.7,.8,.65]:
            for width in [1.5,2,2.5,3,3.5,4,5,1]:
                for cap in [0,1.7,2,2.5]:
                    x=solve(n,pi,width,cap=cap)
                    if x is not None:
                        print(n,pi,width,cap,x,flush=True)
                        exit()
        print(n,'none',flush=True)
