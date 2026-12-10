"""Two-ended three-lane matching for the exact signed zero primal offset."""
import argparse
import json
from collections import defaultdict
from random import Random
from investigate import K1,K2,STRIDE,denominator,geometry,unshift


def labels(n,k,family):
    N=1<<k; P=1<<n; m=P//N; b=(27*n+32)//64
    I=pow(K1,-1,P) if family=='production' else denominator(n)[3]
    K=pow(I,-1,P); J=pow(K2,-1,P); h=min(k,n-2*b)
    s1=n-k-b; s2=max(0,n-k-2*b); H=1<<h
    dual,primal,widths,ell=geometry(n,k,I)
    clear=(m-1)&~((N-1)<<s1)&~((H-1)<<s2)
    rng=Random(10391+k); span=[0]
    for i in range(k):
        v=(rng.getrandbits(n-2*k)<<k) | (1<<i)
        span.extend([x^v for x in span])
    sides=[]
    for side in range(2):
        base=rng.getrandbits(n); row=[]
        for v in span:
            y=unshift(((base^v)*J)%m,b)
            A=I*(y&clear)-side*(STRIDE%P)
            coefficients=[u[0]*(A%m)//m for u in dual]
            p0,p1,p2=[z-sum(i*j for i,j in zip(vec,coefficients)) for z,vec in zip((A%m,0,0),primal)]
            q,rem=divmod(K*(p0-A)+(p1<<s1)+(p2<<s2),m); assert not rem
            row.append((q%N,p1,p2,y>>s1&(N-1),y>>s2&(H-1),p0))
        sides.append(row)
    return sides,k-h,widths[0],str(ell)


def audit(n,k,family):
    (L,R),c,W,ell=labels(n,k,family); N=1<<k; s=max(c,k//2)
    S=1<<s; H=N//S; T=S>>c
    def split(label):
        q,x,y,a,b,noise=label
        return (q%S,x%S,y%T,a%S,b%T),(q//S,x//S,y//T,a//S,b//T),noise
    left,right=([split(v) for v in side] for side in (L,R))
    subtrees=defaultdict(set)
    for prefix,suffix,_ in right: subtrees[prefix].add(suffix)
    class_count=len({frozenset(v) for v in subtrees.values()}); left_count=len({x[1] for x in left})
    def parts(row):
        for idx,(pre,high,noise) in enumerate(row):
            q,x,y,a,b=pre; Q,X,Y,A,B=high
            for t in range(S):
                z=t-q; a1=x+(t^a); a2=y+((t>>c)^b)
                key=((z%S)*S+a1%S)*T+a2%T
                yield key,idx,((Q+(z<0))%H,X+a1//S,Y+a2//T,A,B),noise
    def point(tag,z):
        q,x,y,a,b=tag; t=(q+z)%H
        return x+(t^a),y+(t^b)
    radix=64; rng=Random(11007); salt=rng.getrandbits(64)|1
    def fingerprint(pt):
        x,y=pt; t=(x*0x9e3779b97f4a7c15+y*salt)&((1<<64)-1)
        return (t^(t>>32)^(t>>11))%radix
    cache={}
    def signature(tag):
        if tag not in cache: cache[tag]=sum(1<<(radix*z+fingerprint(point(tag,z))) for z in range(H))
        return cache[tag]
    bins=defaultdict(list)
    for key,idx,tag,noise in parts(right): bins[key].append((idx,tag,noise))
    prefix_pairs=ands=fallback=0; edges=set()
    for key,l,tag,noise in parts(left):
        for r,rt,rnoise in bins.get(key,()):
            prefix_pairs+=1; edge=l*N+r
            if abs(noise-rnoise)>W or edge in edges: continue
            ands+=1; shared=signature(tag)&signature(rt)
            while shared:
                bit=shared&-shared; z=(bit.bit_length()-1)//radix; shared^=bit; fallback+=1
                if point(tag,z)==point(rt,z): edges.add(edge); break
    ref=set()
    # Independent full z walk, without splitting, hashing, or carry boundary states.
    for z in range(N):
        bucket=defaultdict(list)
        for r,(q,x,y,a,b,p0) in enumerate(R):
            t=(z+q)%N; bucket[x+(t^a),y+((t>>c)^b)].append((r,p0))
        for l,(q,x,y,a,b,p0) in enumerate(L):
            t=(z+q)%N
            for r,noise in bucket.get((x+(t^a),y+((t>>c)^b)),()):
                if abs(noise-p0)<=W: ref.add(l*N+r)
    assert ref==edges,(k,family,len(ref),len(edges))
    print(json.dumps(dict(n=n,k=k,family=family,ell=ell,split=s,low_records=2*N*S,right_residuals=class_count,left_suffixes=left_count,
        suffix_entries=class_count*left_count,prefix_pairs=prefix_pairs,signatures=len(cache),high_evals=len(cache)*H,
        intersections=ands,exact_fallback=fallback,edges=len(edges)),separators=(',',':')),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('mode',choices=['gate','native']); args=p.parse_args()
    if args.mode=='gate': audit(16,3,'production'); audit(22,4,'denominator')
    else:
        for family in ('production','denominator'):
            for k in (9,10,11): audit(64,k,family)
