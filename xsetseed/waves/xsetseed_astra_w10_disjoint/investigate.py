"""Physical-tile audits. All writes stay in the current Wave 10 directory."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT.parent / 'xsetseed_astra_w7_primal'))
from geometry import geometry

K1, K2, STRIDE = 0xbf58476d1ce4e5b9, 0x94d049bb133111eb, 0x9e3779b97f4a7c15


def denominator(n):
    a,b = (30*n+32)//64,(27*n+32)//64
    if n==64:
        return 8191,1,32,31489458901606399
    B=1<<b
    q=max(3,(1<<(2*max(1,a//4)))-1)
    while any(q%x==0 for x in range(3,int(q**0.5)+1,2)): q-=2
    r1,r2=1,2
    return q,r1,r2,((B*r2+r1)*pow(q,-1,B*B)%(B*B)+B*B)%(1<<n)


def unshift(x,b):
    result=x
    while x>>b:
        x>>=b
        result^=x
    return result


def rank(values):
    pivots={}
    for v in values:
        while v:
            high=v.bit_length()-1
            if high not in pivots:
                pivots[high]=v
                break
            v^=pivots[high]
    return len(pivots)


def experiment(n,k,family,splits,solve=False,trial=0):
    P,N=1<<n,1<<k
    a,b=(30*n+32)//64,(27*n+32)//64
    q,*_,line=denominator(n)
    I=pow(K1,-1,P) if family=='production' else line
    J,G=pow(K2,-1,P),STRIDE%P
    # Trial zero is the identical physical low lists used in Wave 9A at n=64.
    rng=Random(10391+k+10009*trial)
    span=[(rng.getrandbits(n-2*k)<<k)|(1<<i) for i in range(k)]
    bases=[rng.getrandbits(n) for _ in range(2)]
    spans=[span.copy(),span.copy()]
    crosses=[[1<<i for i in range(k)] for _ in range(2)]
    if trial or n!=64:
        for side in range(2):
            # Own top terms and independently scrambled invertible cross maps.
            spans[side]=[(g^(rng.getrandbits(k)<<(n-k))) for g in spans[side]]
            for _ in range(4*k):
                dest,src=rng.sample(range(k),2)
                crosses[side][dest]^=crosses[side][src]
    if (n!=64 and n%3==0) or trial==2:
        def mix(x):
            x%=P; y=pow(I,-1,P)*(x^(x>>a))%P
            return pow(J,-1,P)*(y^(y>>b))%P
        u=rng.randrange(P)
        bases=[mix(u),mix(u+G)]
        if trial==2:
            pidx,qidx=rng.randrange(N),rng.randrange(N)
            for side,(own,other) in enumerate(((pidx,qidx),(qidx,pidx))):
                for bit in range(k):
                    if own>>bit&1: bases[side]^=spans[side][bit]
                    if other>>bit&1: bases[side]^=crosses[side][bit]<<(n-k)
    header=[n,k,I,J,G]
    info=[]
    for base,side,cross in zip(bases,spans,crosses):
        header.append(base)
        for x,y in zip(side,cross): header.extend([x,y])
        values=[base%(P//N)]
        for vec in side: values += [v^(vec%(P//N)) for v in values]
        h=min(k,n-2*b); s1=n-k-b; s2=max(0,n-k-2*b)
        clear=(P//N-1) & ~((N-1)<<s1) & ~(((1<<h)-1)<<s2)
        ys=[unshift(v*J%(P//N),b) for v in values]
        # Effective F2 dimensions after nonlinear multiplication and clearing.
        C=[y&clear for y in ys]
        masks=[((y>>s1)&(N-1)) | (((y>>s2)&((1<<h)-1))<<k) for y in ys]
        info.append(dict(a1=len({x%(1<<k) for x in masks}),a2=len({x>>k for x in masks}),
                         cleared=len(set(C)),mask_pairs=len(set(masks)),clear_rank=rank(x^C[0] for x in C),
                         decoded_rank=rank(y^ys[0] for y in ys)))
    header.append(len(splits)); ell=[]
    for split in splits:
        r=k-split; m=1<<(n-r)
        dual,_,widths,short=geometry(n,r,I); ell.append(str(short))
        axes=[(u[0]%m,min(m//2,sum(abs(v)*w for v,w in zip(u,widths)))) for u in dual]
        if family=='denominator':
            coeff=[q,0,0]
            for j in (1,2):
                e=q*I*(1<<max(0,n-r-j*b))%m
                coeff[j]=min(e,m-e)
            R=sum(abs(v)*w for v,w in zip(coeff,widths))
            axes.append((q%m,min(m//2,R)))
        header.extend([split,len(axes)])
        for axis,radius in axes: header.extend([axis,radius])
    proc=subprocess.run([ROOT/'.tiles','solve' if solve else 'tile'],input=' '.join(map(str,header)),capture_output=True,text=True)
    if proc.returncode: raise RuntimeError((n,k,family,proc.stderr))
    for row,short in zip(proc.stdout.splitlines(),ell,strict=True):
        print(json.dumps(dict(n=n,k=k,family=family,trial=trial,ell=short,labels=info,**json.loads(row)),separators=(',',':')),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('mode',choices=['gate','small','native','extra','planted']); args=ap.parse_args()
    if args.mode=='gate':
        experiment(12,2,'production',[0,1],True)
        experiment(13,2,'denominator',[0,1],True)
    elif args.mode=='small':
        for n in range(12,25):
            k=max(2,(10*n+32)//64)
            for family in ('production','denominator'): experiment(n,k,family,[1],True)
    else:
        for family in ('production','denominator'):
            for k in (9,10,11):
                experiment(64,k,family,[3] if args.mode=='planted' else [0,1,2,3,k//2],
                           trial={'native':0,'extra':1,'planted':2}[args.mode])
