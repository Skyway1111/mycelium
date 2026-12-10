from itertools import product
import numpy as np
from scipy.optimize import linear_sum_assignment

def trans(g,h):
    tab=np.zeros((4,16),dtype=np.uint8)
    for X,Y in product(range(2),repeat=2):
        for c,e in product(range(2),repeat=2):
            nxt=0
            for u in range(2):
                v=X^u
                aa=u+g+c;bb=v+h+e
                if (aa^bb)&1==Y:nxt|=1<<(2*(aa>>1)+(bb>>1))
            for S in range(16):
                if S>>(2*c+e)&1:tab[2*X+Y,S]|=nxt
    return tab

T={(g,h):trans(g,h) for g,h in product(range(2),repeat=2)}
def such(B):
    size=1<<B
    a,b=np.indices((size,size))
    syms=[2*((a>>j)&1)+((b>>j)&1) for j in range(B)]
    out=[]
    for g,h in product(range(size),repeat=2):
        for S in [3,5,7,11,13,14,10,12,15]:
            z=np.full((size,size),S,np.uint8)
            for j in range(B):z=T[(g>>j)&1,(h>>j)&1][syms[j],z]
            E=(z&S)==S
            if min(E.sum(axis=0))==0 or min(E.sum(axis=1))==0:continue
            i,k=linear_sum_assignment(~E)
            if E[i,k].all():
                out.append((E.sum(),min(min(E.sum(0)),min(E.sum(1))),g,h,S))
    print(B,len(out),sorted(out,reverse=True)[:4],flush=True)
if __name__=='__main__':
    for B in (1,2,3,4,5):such(B)
