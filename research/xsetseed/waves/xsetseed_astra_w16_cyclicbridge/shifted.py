"""Shifted ownership with an orthogonal range index for isolated interior windows."""
from collections import defaultdict
from pathlib import Path
from random import Random
import argparse
import sys

sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'xsetseed_astra_w15_condcube'))
from interior import RangeIndex, windows, segments
from strip import mix, image

def subwords(m):
    s=0
    while True:
        yield s
        s=(s-m)&m
        if s==0: return

def lists(n,a,g,k1,base,free,d,c):
    own=[d<=i%a<c for i in range(n)]
    cuts=[0]+[j for j in range(1,n) if own[j]!=own[j-1]]+[n]
    out=[]
    for side in (True,False):
        runs=[(j,lo,hi) for j,(lo,hi) in enumerate(zip(cuts,cuts[1:])) if own[lo]==side]
        move=sum((1<<hi)-(1<<lo) for _,lo,hi in runs)
        inputs=sum(1<<(j-1) for j,lo,hi in runs if lo)
        records=defaultdict(list)
        for ci in subwords(inputs):
            for sub in subwords(free&move):
                u=(base&move)|sub
                v=0; tr=ci
                for j,lo,hi in runs:
                    m=(1<<(hi-lo))-1
                    carry=(ci>>(j-1))&1 if j else 0
                    z=((u>>lo)&m)+((g>>lo)&m)+carry
                    v|=(z&m)<<lo
                    if hi<n: tr|=(z>>(hi-lo))<<j
                records[tr].append((k1*(u^(u>>a)),k1*(v^(v>>a)),u))
        out.append(records)
    return out

def run(n,native_short=False):
    rng=Random(16991+n+native_short); a=(30*n+32)//64; b=(27*n+32)//64
    s=(12*n+32)//64; p=max(1,(6*n+32)//64); c=s+p
    d=max(1,(4*n+32)//64); mod=1<<c; full=(1<<n)-1
    k1=rng.getrandbits(n)|1; h=max(2,(8*n+32)//64)
    q=(rng.getrandbits(h-1)|(1<<(h-1))|1) if not native_short else 3
    k2=q|(rng.getrandbits(n-c)<<c); g=rng.getrandbits(n); seed=rng.getrandbits(n)
    width=n if n<=15 else min(n,15 if n!=64 or native_short else 8)
    free=sum(1<<j for j in rng.sample(range(n),width)); base=seed&~free
    ml=[0]*n;mh=[0]*n
    for j in range(p): ml[s+j]=1<<j; mh[s+j]=1<<(p+j)
    ext=[i for i in range(n) if not s<=i<c]
    for j,(x,y) in enumerate(zip(ext[:n-2*p],reversed(ext))):
        ml[x]=mh[y]=1<<(2*p+j)
    def syndrome(u):
        return image(mix(u,n,k1,k2),ml)^image(mix((u+g)&full,n,k1,k2),mh)
    target=syndrome(seed)
    ref={base|z for z in subwords(free) if syndrome(base|z)==target}
    blocks=[windows(q,s,p,(target>>(j*p))&((1<<p)-1)) for j in (0,1)]
    A,B=lists(n,a,g,k1,base,free,d,c)
    found=set();passed=queries=0
    for tr in A.keys()&B.keys():
        buckets=defaultdict(list)
        for l,h,u in B[tr]:
            buckets[l%mod,h%mod].append(((l>>b)%mod,(h>>b)%mod,u))
        for beta,records in buckets.items():
            tree=RangeIndex(records)
            for l,h,u in A[tr]:
                segs=[[segments(blocks[i],(v+beta[i])%mod,(v>>b)+carry,mod)
                       for carry in (0,1)] for i,v in enumerate((l,h))]
                for e in (0,1):
                    for f in (0,1):
                        queries+=1
                        for other in tree.lookup(segs[0][e],segs[1][f]):
                            z=u|other; passed+=1
                            ok=True
                            for raw,part,guess in ((z,l,e),((z+g)&full,h,f)):
                                y=k1*(raw^(raw>>a)); bm=(1<<b)-1
                                if (((part&bm)+((y-part)&bm))>>b)!=guess:
                                    ok=False;break
                            if ok and syndrome(z)==target:
                                assert z not in found
                                found.add(z)
    assert found==ref and seed in found
    return n,q,s,p,d,1<<width,queries,passed,len(found)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('widths',nargs='*',type=int)
    print('n,residue,start,width,shift,oracle_seeds,range_calls,visits,answers',flush=True)
    for n in ap.parse_args().widths or [*range(12,25),64]:
        print(*run(n),sep=',',flush=True)
        if n==64: print(*run(n,True),sep=',',flush=True)
