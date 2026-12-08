import numpy as np, json
from scipy.spatial import ConvexHull
from scipy.optimize import linprog
from itertools import product
from fractions import Fraction as F
from fit_kernel import memory

def make(params,rho,ng):
    P=memory(params);D=np.diag([-1]+[1]*len(params))
    mats=[D@np.linalg.matrix_power(P,k)/rho for k in range(1,ng+1)]
    v=np.array([np.ones(len(P)),-np.ones(len(P))])
    for i in range(120):
        S=np.unique(np.round(np.vstack([v]+[v@m.T for m in mats]),9),axis=0)
        if np.linalg.matrix_rank(S-S[0])<len(P):
            v=S; continue
        h=ConvexHull(S)
        w=S[h.vertices]
        if len(w)==len(v) and np.allclose(w,v):break
        if i%20==0: print('step',i,len(w),flush=True)
        v=w
    return v,np.max(abs(v))

if __name__=='__main__':
    params=[.25,.295];v,b=make(params,.5995,3)
    print(len(v),b)
    q=np.rint(v*1000000).astype(int)
    h=ConvexHull(q)
    # facet vertex indices; verifier uses integer cross products
    with open('carry_polytope.json','w') as f:json.dump(dict(params=['1/4','59/200'],scale=1000000,vertices=q.tolist(),faces=h.simplices.tolist()),f)
