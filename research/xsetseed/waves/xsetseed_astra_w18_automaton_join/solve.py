"""Exact whole-domain reporter. JSON on stdin/file; integers and stride/matrix rows in binary coordinates."""
import argparse
from collections import defaultdict
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
from random import Random
import subprocess
import sys
import tempfile
from check_reporter import cover,grid,HERE
from primitive import visible
sys.path.insert(0,str(HERE.parent/'xsetseed_astra_w16_carryhulls'))
from solvers import Elim,invshift,lin,mix,shifts,unmix


def choose(n,stride):
    a,b=shifts(n)
    cut=a//4
    best=(Fraction(1),cut,[],0)
    limit=max(0,n-2*b-cut)
    for length in range(13,limit+1):
        mask=(1<<length)-1
        blocks=[]
        start=0
        while start+length<=limit:
            if all(((stride>>(lane+start))&mask) in (0,mask) for lane in (0,a)):
                blocks.append((start,length));start+=length
            else:start+=1
        if not blocks:continue
        for s in range(1,length-1):
            theta=Fraction((length-s)*(length-s-1),length*(length-1))
            perblock=Fraction(1,2**s)/theta**4
            if perblock>=1:continue
            for d,(h,L) in enumerate(blocks,1):
                g=(a+s*d)//4
                if h+L>n-2*b-g:break
                score=perblock**d
                if score<best[0]:best=(score,g,blocks[:d],s)
    # Mixed lengths have a larger certified saving on iid stride columns.
    starts=[];sizes=[];score=Fraction(1);h=0
    while h<n//32:
        end=h+1
        while end<n//32 and all(((stride>>(lane+end))^(stride>>(lane+h)))&1==0 for lane in (0,a)):
            end+=1
        L=end-h
        if 13<=L<=20:
            s=L-12
            theta=Fraction(132,L*(L-1))
            starts.append((h,L));sizes.append(s)
            score/=theta**4*(1<<s)
        h=end
    g=(a+sum(sizes))//4
    if score<best[0] and all(h+L<=n-2*b-g for h,L in starts):
        best=(score,g,starts,sizes)
    return best[1:]


def product_report(n,g,k1,k2,G,rows,runs,selectors):
    p=n-g;N=1<<n;a,b=shifts(n)
    raw_mask=(1<<p)-1
    vs=visible(n,p)
    widths=[1<<(hi-lo) for lo,hi in vs]
    def proj(v,rounded=False):
        result=[]
        for (lo,_),mod in zip(vs,widths):
            x,rem=divmod(v,1<<lo)
            if rounded and lo and (2*rem>(1<<lo) or (2*rem==1<<lo and x&1)):x+=1
            result.append(x%mod)
        return tuple(result)
    def add(u,v):
        return tuple((i+j)%m for i,j,m in zip(u,v,widths))
    W=2*((1<<(n-a))-1)
    def radial(j):
        centers={proj(k1*z,True) for z in range(-j*W,j*W+1)}
        E=list(product(*(range(1-3*j,3*j) if lo else (0,) for lo,_ in vs)))
        return {add(c,e) for c in centers for e in E}
    two,five=radial(2),radial(5)
    owner={};centers=[]
    for tag in product(*(range(m) for m in widths)):
        if tag in owner: continue
        centers.append(tag)
        for v in two:owner.setdefault(add(tag,v),tag)
    ids=set(centers)
    links={c:[t for v in five if (t:=add(c,v)) in ids] for c in centers}
    cols=[[sum(((row[side]>>j)&1)<<i for i,row in enumerate(rows)) for j in range(n)] for side in range(2)]
    target=sum(row[2]<<i for i,row in enumerate(rows))
    elim=Elim(cols[0][p:]+cols[1][p:])
    anchor_shift=proj(k1*G)
    i1,i2=pow(k1,-1,N),pow(k2,-1,N)
    def rec(x,side):
        y=invshift(i2*x&raw_mask,b,n)
        raw=y*i1
        edge=0
        for h,L in runs:
            word=(raw>>h)&((1<<L)-1)
            edge|=((word^(word>>1)^((word&1)<<(L-1))))<<h
        tag=proj(y)
        if side==0:tag=add(tag,anchor_shift)
        key,aff=elim.reduce(lin(cols[side],x)^(target if side==0 else 0))
        return owner[tag],edge,key,aff
    hits=set()
    for sel in selectors:
        posts=defaultdict(list)
        for x in range(1<<p):
            cell,edges,key,aff=rec(x,0)
            posts[cell,edges&sel,key].append((x,aff))
        for y in range(1<<p):
            own,edges,key,aff=rec(y,1)
            for cell in links[own]:
                for x,lift in posts.get((cell,edges&sel,key),()):
                    for hi in elim.lifts(lift^aff):
                        left=x|((hi&((1<<g)-1))<<p)
                        right=y|((hi>>g)<<p)
                        u=unmix(left,n,k1,k2)
                        if mix(u+G,n,k1,k2)==right:hits.add(u)
    return sorted(hits)


def solve(spec,product_group=False):
    n,k1,k2,stride=map(int,[spec['n'],spec['K1'],spec['K2'],spec['G']])
    rows=spec['rows'];a,b=shifts(n);N=1<<n
    if n<8 or not(k1&k2&1) or len(rows)!=n:
        raise ValueError('need n >= 8, odd multipliers and n observation rows')
    if any(not (0<=l<N and 0<=r<N and t in (0,1)) for l,r,t in rows):
        raise ValueError('row exceeds its word width or target is nonbinary')
    rank=Elim([l|(r<<n) for l,r,_ in rows])
    if len(rank.pivots)!=n:raise ValueError('observation matrix lacks full rank')
    if 'cut' in spec:
        g=spec['cut'];runs=list(map(tuple,spec['runs']));s=spec['s']
    else:g,runs,s=choose(n,stride)
    if not (0<=g<n):raise ValueError('invalid missing prefix width')
    known=visible(n,n-g)
    low=known[0][1] if known and known[0][0]==0 else 0
    sizes=[s]*len(runs) if isinstance(s,int) else s
    if len(runs)!=len(sizes):raise ValueError('one selector size per block required')
    end=0
    for (h,L),block_s in sorted(zip(runs,sizes)):
        if h<end or h+L>min(low,n-a) or not (1<=block_s<=L-2):raise ValueError('invalid signature block')
        if any(((stride>>(h+lane))&((1<<L)-1)) not in (0,(1<<L)-1) for lane in (0,a)):
            raise ValueError('incompatible stride block')
        end=h+L
    selectors=cover(runs,s)
    k1%=N;k2%=N;stride%=N
    if product_group or n>64 or g>20 or not (HERE/'reporter').exists():
        return product_report(n,g,k1,k2,stride,rows,runs,selectors)
    vis,axes=grid(n,g,k1)
    words=[n,g,n,0,'file',stride,k1,k2,vis,len(runs)]
    words.extend(x for run in runs for x in run)
    words.extend([len(selectors),*selectors,len(axes)])
    words.extend(x for axis in axes for x in axis)
    words.extend(x for row in rows for x in row)
    with tempfile.NamedTemporaryFile(mode='w',dir=HERE,suffix='.case') as f:
        f.write(' '.join(map(str,words)));f.flush()
        res=subprocess.check_output([str(HERE/'reporter'),f.name],text=True)
    return list(map(int,res.split()))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('json',type=Path,nargs='?')
    ap.add_argument('--product',action='store_true')
    ap.add_argument('--selfcheck',action='store_true')
    args=ap.parse_args()
    if args.selfcheck:
        rng=Random(18118)
        for n,g in [(8,0),(10,0),(12,2),(14,0),(15,1),(20,1)]:
            N=1<<n;a,b=shifts(n)
            stride=rng.randrange(N);L=min(5,a) if not g else max(0,n-2*b-g)
            runs=[(0,L)] if L>=3 else []
            selector_size=1
            if n==14:runs=[(0,3),(3,4)];selector_size=[1,2]
            for h,l in runs:
                for lane in (0,a):stride&=~(((1<<l)-1)<<(h+lane))
            k1,k2=(rng.randrange(N)|1 for i in range(2))
            u=rng.randrange(N);l=mix(u,n,k1,k2);r=mix(u+stride,n,k1,k2)
            rows=[[1<<i,rng.randrange(N)] for i in range(n)]
            for row in rows:row.append(((row[0]&l).bit_count()^(row[1]&r).bit_count())&1)
            spec=dict(n=n,K1=k1,K2=k2,G=stride,rows=rows,cut=g,runs=runs,s=selector_size)
            ref=solve(spec)
            assert u in ref
            if n<=15:assert ref==solve(spec,True)
            else:assert ref==solve({k:v for k,v in spec.items() if k not in ('cut','runs','s')})
            print('public entry',n,g,len(ref))
    else:
        spec=json.loads(args.json.read_text()) if args.json else json.load(sys.stdin)
        print(json.dumps(solve(spec,args.product)))
