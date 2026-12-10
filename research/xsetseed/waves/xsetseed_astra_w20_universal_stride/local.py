"""Exact seam and projected row covers, and automatic normalized-run selection."""
from fractions import Fraction as Q
from functools import cache
from pathlib import Path
import argparse
import json
import sys
from physical import HERE,W19,native,w19
from covers import moments
from midpoint import normalization,shear
from cap_rates import PARAMS,certified
import signed
from bounds import bits,logq
from markers import transitions
from check_reporter import grid
from solvers import Elim,shifts

@cache
def lower_rows(k,s,t,good):
    m=1<<(k+1);out=[]
    for x in range(m):
        states={0:15}
        for i in range(k+1):
            tr=transitions((s>>i)&1,(t>>i)&1);v=(x>>i)&1;nxt={}
            for w,subset in states.items():
                if i==k:subset&=~(1<<good)
                for b in (0,1):
                    z=tr[subset][2*v+b]
                    if z:nxt[w|(b<<i)]=z
            states=nxt
        out.append(tuple(states))
    return out


def split_factor(L,s,t,k,good):
    hi=L-k;H=1<<hi;m=1<<(k+1);N=1<<L
    d=(s//(1<<k)+(good&1))%H;e=(t//(1<<k)+(good>>1))%H
    if hi<2 or (d|e)% (H//4) or ((d^e)&(H//4)):raise ValueError('upper projections lack a common affine part')
    bad=lower_rows(k,s,t,good);rev=[[] for _ in range(m)]
    for x,ys in enumerate(bad):
        for y in ys:rev[y].append(x)
    left=[];right=[];active=(d>>(hi-2))&1
    for x in range(N):
        left.append([x>>k,H+(x%m)])
        right.append([shear((x>>k)^d^e,hi,active)]+[H+v for v in rev[x%m]])
    return [left,right]


def proj_factor(L,s,t,k):
    N=1<<L;m=1<<k
    try:
        mx,my,active=normalization(s,t,L)
    except ValueError:
        mx=my=active=None
    if mx is not None:
        from midpoint import constant_neighbors
        adj=[sorted({(v^mx)//m for v in constant_neighbors(shear(y^my,L,active),L)}) for y in range(N)]
    else:
        adj=[]
        for y in range(N):
            # Reversal of an edge is obtained by complementing both translated raw inputs.
            states={0:15}
            for i in range(L):
                tr=transitions((s>>i)&1,(t>>i)&1);v=(y>>i)&1;nxt={}
                for x,subset in states.items():
                    for b in (0,1):
                        z=tr[subset][2*v+b]
                        if z:
                            key=x|(b<<i if i>=k else 0);nxt[key]=nxt.get(key,0)|z
                states=nxt
            adj.append(sorted(x//m for x in states))
    return [[[v//m] for v in range(N)],adj]


def local_factor(G,a,spec):
    kind=spec['kind']
    if kind=='signed':return signed.factor(G,a,spec)
    if kind not in ('seam','projected'):return w19.factor(G,a,spec)
    [(h,L)]=spec['blocks'];N=1<<L;s=(G>>h)%N;t=(G>>(a+h))%N
    keys=split_factor(L,s,t,spec['k'],spec['good']) if kind=='seam' else proj_factor(L,s,t,spec['k'])
    return [(h,L)],keys[::-1] if spec.get('reverse') else keys


def seam_mom(L,k,E):
    q=1<<(k+1);return Q(2),1+Q(E,q),Q(1,1<<(L-k))+Q(E,q*q)


def proj_mom(L,k,E):
    N=1<<L;return Q(1),Q(E,N),Q((1<<k)*E,N*N)


def gain(m):
    a,b,c=m
    lo,hi=logq((a*b)**3*c*c)
    return -hi/8,-lo/8

@cache
def normalized_projected_edges(L):
    tr=transitions(0,0);counts={15:1}
    for i in range(L):
        nxt={}
        for q,v in counts.items():
            dest=tr[q] if i else (tr[q][0]|tr[q][2],tr[q][1]|tr[q][3])
            for state in dest:
                if state:nxt[state]=nxt.get(state,0)+v
        counts=nxt
    return sum(counts.values())

@cache
def clean_choices(L):
    E=normalized_projected_edges(L)
    opts=[(gain(proj_mom(L,1,E)),('projected',1,0),proj_mom(L,1,E))]
    for k in range(1,L-1):
        m=seam_mom(L,k,2*(1<<(k+1)))
        opts.append((gain(m),('seam',k,0),m))
    if L in PARAMS:
        val,aa,bb=certified(L);opts.append((val,('midpoint',0,0),None))
    return max(opts,key=lambda z:z[0][0])


def normalized_factor(G,a,item):
    if not item.get('normalized'):return local_factor(G,a,item)
    [(h,L)]=item['blocks'];N=1<<L;mx,my,active=normalization((G>>h)%N,(G>>(a+h))%N,L)
    kind,k=item['kind'],item['k'];left,right=split_factor(L,0,0,k,0) if kind=='seam' else proj_factor(L,0,0,k)
    tables=[[left[x^mx] for x in range(N)],[right[shear(y^my,L,active)] for y in range(N)]]
    return [(h,L)],tables[::-1] if item.get('reverse') else tables


def iid_plan(n,G):
    a,b=shifts(n);end=min(n-a,(62*n)//1600);joint=[((G>>i)&1)|(((G>>(a+i))&1)<<1) for i in range(end)]
    parts={};history=[];i=0
    while i<end:
        j=i+1
        while j<end and joint[j]==joint[i]:j+=1
        r=j-i
        if 5<=r<=16 and len(history)>=2 and max(history[-2:])<=4 and j<end:
            L=r+1+int((joint[j]^joint[i])==3)
            if L>=7 and i+L<=end:parts.setdefault(L,[]).append([i,L])
        history.append(r);i=j
    logs=[Q(0),Q(0)];area=Q(0);factors=[]
    for L,spans in sorted(parts.items()):
        _,(kind,k,_),mom=clean_choices(L)
        if kind=='midpoint':
            d=len(spans);slack=0;lo,hi=0,d+1
            while lo+1<hi:
                md=(lo+hi)//2
                if md**3<=d*d:lo=md
                else:hi=md
            slack=lo+(lo**3<d*d);thr=int((Q(PARAMS[L][0],20)*d-5*slack)//1)
            factors.append(dict(kind=kind,blocks=spans,threshold=thr));_,aa,bb=certified(L)
            logs=[v+d*aa for v in logs];area+=d*bb
        else:
            x,y,z=(logq(v)[1] for v in mom)
            for span in spans:
                rev=logs[0]<logs[1];logs[0]+=y if rev else x;logs[1]+=x if rev else y;area+=z
                factors.append(dict(kind=kind,blocks=[span],k=k,good=0,normalized=True,reverse=rev))
    g=max(0,min(n-2*b-end,round((a+max(logs)-area)/4)))
    return g,factors


def solve(spec,python=False):
    n=spec['n'];N=1<<n;G=spec['G']%N;k1=spec['K1']%N;k2=spec['K2']%N;rows=spec['rows']
    if n<8 or not(k1&k2&1) or len(rows)!=n or any(not(0<=l<N and 0<=r<N and t in (0,1)) for l,r,t in rows):raise ValueError('invalid instance')
    if len(Elim([l|(r<<n) for l,r,_ in rows]).pivots)!=n:raise ValueError('matrix lacks full rank')
    g,fs=(spec['cut'],spec['factors']) if 'cut' in spec else iid_plan(n,G)
    a,_=shifts(n);seen,axes=grid(n,g,k1);factors=[]
    for f in fs:
        if f['kind'] not in ('projected','seam','midpoint','signed','markers'):raise ValueError('unsupported factor')
        if f.get('mode','all')!='all':raise ValueError('an explicit marker factor must include both tails')
        if any(h<0 or w<1 or h+w>n-a or (seen+1)&((1<<(h+w))-1) for h,w in f['blocks']):raise ValueError('hidden raw digit')
        factors.append(normalized_factor(G,a,f))
    prep=seen,axes,factors
    if n<=64 and g<=20 and all(sum(w for _,w in ss)<=25 for ss,_ in factors) and not python and (HERE/'physical').exists():return native(n,g,n,0,'file',G,k1,k2,[prep],rows)
    return w19.prefix(n,k1,k2,G,rows,g,prep)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('instance',nargs='?',type=Path);p.add_argument('--python',action='store_true');args=p.parse_args()
    print(json.dumps(solve(json.loads(args.instance.read_text()) if args.instance else json.load(sys.stdin),args.python)))
