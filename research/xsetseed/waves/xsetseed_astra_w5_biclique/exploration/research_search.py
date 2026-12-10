import numpy as np
from scipy.spatial import ConvexHull
from scipy.optimize import linprog
from itertools import product


def kernel(a,b):
    # states: current is zero; current immediately follows zero; other
    P=np.array([[0.,1,0],[a,0,1-a],[b,0,1-b]])
    pi=np.array([b,b,1-a])/(2*b+1-a)
    return P,pi

def radius(a,b,steps=40):
    P,pi=kernel(a,b)
    S=np.diag([-1.,1,1]) @ P / .6
    v=np.array([[1.,1,1],[-1.,-1,-1]])
    for i in range(steps):
        cand=np.unique(np.round(np.vstack([v,v@P.T,v@S.T]),12),axis=0)
        if len(cand)<4 or np.linalg.matrix_rank(cand-cand[0])<3:
            v=cand
            continue
        w=cand[ConvexHull(cand).vertices]
        peak=np.max(np.abs(w@pi))
        if peak>1.000001: return -peak
        if len(w)==len(v) and np.allclose(w,v): return len(w)
        v=w
    return 0

if __name__=='__main__':
    for a in np.arange(.16,.46,.01):
        for b in np.arange(.2,.55,.01):
            x=radius(a,b)
            if x>=0: print(round(a,3),round(b,3),x,flush=True)
