"""Numerical frontier check on all one- and two-bit stride pairs."""
from itertools import product
import json
import numpy as np
from scipy.optimize import linprog


def profile(B,g,h):
    n=1<<B
    E=set()
    for u,v,c,e in product(range(n),range(n),range(2),range(2)):
        E.add((u^v,((u+g+c)^(v+h+e))&(n-1)))
    missing=sorted(set(product(range(n),repeat=2))-E)
    edges=sorted(E)
    rect=[(a,b) for a in range(1,1<<n) for b in range(1,1<<n)]
    areas=np.array([a.bit_count()*b.bit_count()/n**2 for a,b in rect])
    loads=np.array([[a.bit_count()/n for a,b in rect],[b.bit_count()/n for a,b in rect]])
    def incidence(edge):
        x,y=edge
        return [(a>>x&b>>y&1)!=0 for a,b in rect]
    req=-np.array([incidence(e) for e in edges],dtype=float)
    absent=np.array([incidence(e) for e in missing],dtype=bool)
    def solve(ok,c,d):
        A=np.block([[req[:,ok],np.zeros((len(E),1))],[loads[:,ok],-np.ones((2,1))]])
        b=np.r_[-np.ones(len(E)),0,0]
        r=linprog(np.r_[c*areas[ok],d],A_ub=A,b_ub=b)
        assert r.success
        return r.x[-1],areas[ok]@r.x[:-1]
    ok=np.ones(len(rect),dtype=bool)
    # Endpoints via lexicographic tie breaking with a small secondary cost.
    pts=[solve(ok,1.e-7,1.),solve(ok,1.,1.e-7)]
    def split(a,b):
        if b[0]-a[0]<1.e-7:return []
        c=solve(ok,b[0]-a[0],a[1]-b[1])
        if (c[1]-a[1])*(b[0]-a[0])-(c[0]-a[0])*(b[1]-a[1])>=-1.e-8:return []
        return [*split(a,c),c,*split(c,b)]
    frontier=[pts[0],*split(*pts),pts[1]]
    ps=min(l**3*p for l,p in frontier)
    pu=1.
    for bits in range(1<<len(missing)):
        fixed=[j for j in range(len(missing)) if bits>>j&1]
        ok=~np.any(absent[fixed],axis=0) if fixed else np.ones(len(rect),dtype=bool)
        l,_=solve(ok,0.,1.)
        pu=min(pu,l**3*(n*n-len(fixed))/(n*n))
    return dict(B=B,g=g,h=h,edges=len(E),sum_estimate=round(ps,10),union_estimate=round(pu,10))

if __name__=='__main__':
    for B in (1,2):
        for g,h in product(range(1<<B),repeat=2):
            print(json.dumps(profile(B,g,h)),flush=True)
