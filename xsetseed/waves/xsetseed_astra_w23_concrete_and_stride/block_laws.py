"""Stationary carry law and exact finite-alphabet comparisons on adjoining sites."""
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import lcm
from pathlib import Path
import csv
import numpy as np
from structural import HERE
FAMILIES=[('001','010'),('0001','0010'),('01','001')]

def digit(s,h,L):
    return sum(int(s[(h+j)%len(s)])<<j for j in range(L))

def carry(s,p,h):
    a,b=0,1
    for j in range(h,h+lcm(len(p),len(s))):
        u=p[j%len(p)]
        v,w=(u,1-u) if s[j%len(s)]=='1' else (0,u)
        a,b=v+w*a,w*b
    return a/(1-b)

@cache
def arrays(s,t,h,L):
    n=1<<L
    u=np.arange(n)[:,None];v=u.T
    return [(u^v)*n+(((u+digit(s,h,L)+i)^(v+digit(t,h,L)+j))&(n-1))
            for i,j in product(range(2),repeat=2)]

def kernel(s,t,h,L,p,exact=False):
    n=1<<L
    half=Q(1,2) if exact else .5
    a,b=carry(s,p,h),carry(t,[half],h)
    weights=[np.prod([p[(h+j)%len(p)] if x>>j&1 else 1-p[(h+j)%len(p)] for j in range(L)])
             for x in range(n)]
    K=np.zeros((n,n),dtype=object if exact else float)
    for (i,j),ids in zip(product(range(2),repeat=2),arrays(s,t,h,L)):
        w=(a if i else 1-a)*(b if j else 1-b)
        for x,row in enumerate(ids):
            np.add.at(K.ravel(),row,w*weights[x])
    return (K+K.T)/2

def rho(K):
    return max(abs(np.linalg.eigvalsh(np.asarray(K,float)-1/len(K))))

def explore():
    from scipy.optimize import minimize
    for s,t in FAMILIES:
        for L in (2,3):
            period=lcm(len(s),len(t))
            def obj(p):return max(rho(kernel(s,t,h,L,p)) for h in range(period))
            res=minimize(obj,[.5]*period,method='Nelder-Mead',bounds=[(.05,.95)]*period,
                         options={'maxiter':500,'xatol':1e-5})
            print(s,t,L,res.fun,res.x,flush=True)

if __name__=='__main__':
    if __import__('sys').argv[1:]==['--search']: explore()
    else:
        for s,t in FAMILIES:
            p=[Q(1,2)] if s!='0001' else list(map(Q,('1/2','1/2','1/3','2/3')))
            for L in (2,3):
                print(s,t,L,[round(rho(kernel(s,t,h,L,p,True)),5) for h in range(lcm(len(s),len(t)))])
