"""Search for uniform-marginal block kernels that can be iterated along the carry DFA."""
from functools import cache
from itertools import product
from math import lcm
from pathlib import Path
import sys
import numpy as np
from scipy.sparse.csgraph import maximum_bipartite_matching,connected_components
from scipy.sparse import csr_matrix
from graph import digit
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'xsetseed_astra_w19_rectjoin'))
from markers import transitions


def exits(s,t,L,entry):
    n=1<<L;x=np.arange(n);q=np.full((n,n),entry,dtype=np.int8)
    for i in range(L):
        table=np.array(transitions(s>>i&1,t>>i&1));symbol=2*((x[:,None]>>i)&1)+((x>>i)&1)
        q=table[q,symbol]
    return q


def kernel(mask):
    n=len(mask);match=maximum_bipartite_matching(csr_matrix(mask),perm_type='column')
    if min(match)<0:return None
    # Retain only edges lying on some perfect matching.
    m=mask[:,match];_,ids=connected_components(csr_matrix(m),directed=True,connection='strong');m=m&(ids[:,None]==ids)
    if ids.max():return None
    k=m.astype(float)
    for _ in range(80):k/=k.sum(1,keepdims=True);k/=k.sum(0)
    return np.linalg.svd(k-1/n,compute_uv=False)[0]


def scan(a,b,L):
    P=lcm(len(a),len(b));phases=list(range(P));possible=[q for q in range(1,16) if q&9 and q&6]
    good={(h,q) for h in phases for q in possible}; transfers={(h,q):exits(digit(a,L,h),digit(b,L,h),L,q) for h,q in good}
    last={}
    while good:
        keep={};seen={}
        for h,q in good:
            eligible=[r for r in possible if ((h+L)%P,r) in good];mask=np.isin(transfers[h,q],eligible)
            key=mask.tobytes();sv=seen.get(key,False)
            if sv is False:sv=seen[key]=kernel(mask)
            if sv is not None:keep[h,q]=sv
        if set(keep)==good:return sorted(keep.items())
        last=keep;good=set(keep)
    return []

if __name__=='__main__':
    from argparse import ArgumentParser
    p=ArgumentParser();p.add_argument('widths',nargs='*',type=int,default=[2,3,4,5,6]);args=p.parse_args()
    print('first,second,width,viable_states,smallest_norm,largest_norm')
    for L in args.widths:
        for a,b in [('0','01'),('0001','0010'),('01','001'),('001','010')]:
            data=scan(a,b,L);v=[val for _,val in data];print(a,b,L,len(data),min(v,default=1),max(v,default=1),sep=',',flush=True)
