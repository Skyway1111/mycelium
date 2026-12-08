"""Column generation after symmetrizing the high Gray coordinates of a constant block."""
from argparse import ArgumentParser
from itertools import combinations,combinations_with_replacement,product
from pathlib import Path
from math import comb
import json
import numpy as np
from scipy.optimize import linprog
from graph import relation

HERE=Path(__file__).resolve().parent

def shells(L,k):
    b=1<<k;A=relation(L,0,0);x,y=np.where(A);u=(x^y)>>k;d=np.array([i.bit_count() for i in range(1<<(L-k))]);h=d[u^(u>>1)];return sorted(set(zip(map(int,x%(b)),map(int,y%b),map(int,h))))


def maps(d,t):
    q=1<<t
    for col in combinations_with_replacement(range(q),d):
        span={0}
        for v in col:span|={u^v for u in span}
        if len(span)!=q:continue
        hist=[]
        for h in (0,1,2):
            row=np.zeros(q,dtype=int)
            for I in combinations(col,h):
                v=0
                for j in I:v^=j
                row[v]+=1
            hist.append(row)
        yield col,np.array(hist)


def coverage(events,k,col,A,B):
    d=len(col);t=max(col).bit_length();q=1<<t;z=np.arange(q);row=[];s=np.arange(len(A))//q
    hist=next(h for c,h in maps(d,t) if c==col)
    for i,j,h in events:
        # Numerator is integral under a uniform high shift and coordinate permutation.
        cnt=sum(int(A[i*q+x])*sum(int(B[j*q+(x^y)])*int(hist[h,y]) for y in z) for x in z)
        row.append(cnt/(q*comb(d,h)))
    return np.array(row)


def optimize(L,k,price,steps,seed=22):
    rng=np.random.default_rng(seed);b=1<<k;d=L-k;events=shells(L,k);I,J,H=np.array(events).T; specs=[];max_t=2 if k<=2 else 1
    for t in range(max_t+1):
        q=1<<t;N=b*q;z=np.arange(q);cnt=1<<N
        # A simultaneous shift of every high symbol lets us keep just one
        # representative per orbit of candidate left sets.
        m=np.arange(1,cnt,dtype=np.uint32);ids=np.arange(N);acts=[(ids//q)*q+((ids%q)^j) for j in z];m=m[np.all([m<=np.sum(((m[:,None]>>act)&1)*(1<<ids),1) for act in acts[1:]],axis=0)] if q>1 else m
        A=((m[:,None]>>ids)&1).astype(float);p=A.sum(1)/N
        orbits=list(maps(d,t));
        for col,hist in orbits:
            meta=np.zeros((len(events),N,N),float)
            for e,(i,j,h) in enumerate(events):meta[e,i*q:(i+1)*q,j*q:(j+1)*q]=hist[h][z[:,None]^z]/(q*comb(d,h))
            specs.append((t,col,meta.reshape(len(events),-1),A,p))
    n=len(events);columns=[np.ones(n)];weights=[(1.,1.)];codes=[(0,tuple([0]*d),tuple([1]*b),tuple([1]*b))];known=set(codes);best=1;pa,pb=price
    for it in range(steps):
        ab=np.array(weights);c=pa*ab[:,0]+pb*ab[:,1]+ab.prod(1);lp=linprog(c,A_ub=-np.stack(columns).T,b_ub=-np.ones(n),bounds=(0,None),method='highs',options={'threads':1});assert lp.success
        mass=lp.x;al,ar=ab.T@mass;be=ab.prod(1)@mass;obj=(al*ar)**1.5*be
        if it%8==0:print(L,k,price,it,obj,int((mass>1e-9).sum()),len(columns),flush=True)
        if obj<best-1e-8:
            best=obj;sel=np.flatnonzero(mass>1e-10);den=10**7;W=np.ceil(den*mass[sel]).astype(int)+1
            cert=dict(L=L,k=k,den=den,rectangles=[[list(codes[j][1]),list(codes[j][2]),list(codes[j][3]),int(w)] for j,w in zip(sel,W)])
            (HERE/f'orbit-{L}-{k}.json').write_text(json.dumps(cert,separators=(',',':'))+'\n')
        dual=-lp.ineqlin.marginals;new=[]
        for t,col,meta,A,p in specs:
            q=1<<t;N=b*q;W=(dual@meta).reshape(N,N);h=A@W-(pb+p[:,None])/N;g=np.maximum(h,0).sum(1)-pa*p;top=np.argsort(g)[-min(4,len(g)):]
            for j in top:
                if g[j]<=1e-8:continue
                a=A[j].astype(np.int8);bb=(h[j]>0).astype(np.int8);code=t,col,tuple(map(int,a)),tuple(map(int,bb))
                if code not in known:new.append((g[j],code,p[j],bb.mean(),meta@(a[:,None]*bb).ravel()))
        if not new:break
        for _,code,aa,bb,cv in sorted(new,key=lambda z:-z[0])[:170]:
            if code in known:continue
            known.add(code);codes.append(code);weights.append((aa,bb));columns.append(cv)
    return best

if __name__=='__main__':
    p=ArgumentParser();p.add_argument('L',type=int);p.add_argument('k',type=int);p.add_argument('--steps',type=int,default=55);p.add_argument('--prices',default='.7:.7');a=p.parse_args()
    for v in a.prices.split(','):optimize(a.L,a.k,tuple(map(float,v.split(':'))),a.steps)
