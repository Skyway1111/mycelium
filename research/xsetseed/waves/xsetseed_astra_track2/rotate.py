"""Inside-out rotational quartets and dimension of observations transportable through rotation."""
import json
import numpy as np
from model import G,K1,K2,dense,parameters,pivots

def run(n):
    m,a,b=parameters(n);rows,_=dense(n,0);iv=pow(K1,-1,1<<n)
    def rot(x,r):return ((x<<r)&m)|(x>>(n-r))
    def first(x):return ((x^(x>>a))*K1)&m
    def final(y):return ((y^(y>>b))*K2)&m
    def undo(y):
        v=y*iv&m;j=a
        while j<n:
            v^=v>>j;j*=2
        return v
    shifts=(1,n//3,n//2)
    totals={r:[0,0,0] for r in shifts}
    N=1<<min(20,n) if n==64 else 1<<n
    rng=np.random.default_rng(8291)
    for st in range(0,N,1<<18):
        size=min(N-st,1<<18)
        u=rng.integers(0,1<<64,size,dtype='uint64') if n==64 else np.arange(st,st+size,dtype='uint64')
        yl,yh=first(u),first((u+G)&m)
        for r in shifts:
            vl,vh=rot(yl,r),rot(yh,r)
            attainable=first((undo(vl)+G)&m)==vh
            both=(final(vl)==rot(final(yl),r))&(final(vh)==rot(final(yh),r))
            totals[r][0]+=int(attainable.sum());totals[r][1]+=int(both.sum());totals[r][2]+=int((both&attainable).sum())
    result={}
    for r in shifts:
        rotated=[rot(w&m,r)|(rot(w>>n,r)<<n) for w in rows]
        result[r]=dict(attainable=totals[r][0],second_round_rotation=totals[r][1],both=totals[r][2],
                       shared_observation_dim=2*n-len(pivots(rows+rotated)))
    return dict(n=n,N=N,shifts=result)
if __name__=='__main__':print(json.dumps([run(n) for n in (12,16,20,24,64)],indent=1))
