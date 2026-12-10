"""One structured last stage with an optional arbitrary high correction."""
from collections import defaultdict
from functools import lru_cache
from itertools import product
from pathlib import Path
from random import Random
import argparse
import sys
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "xsetseed_astra_w15_crossjoin"))
from certify import Packed, bits, circuit, mask, mix, near, subs, supports, undo, xor_cut
from joins import affine

def invshift(x, b, n):
    while b < n:
        x = x ^ (x >> b)
        b *= 2
    return x

def runs(s):
    while s:
        pos=(s&-s).bit_length()-1
        length=((s+(1<<pos))&~s).bit_length()-1-pos
        yield pos,length
        s ^= mask(length)<<pos

def scatter(values,positions):
    out=values*0
    for j,p in enumerate(positions):
        out |= ((values>>j)&1)<<p
    return out

def coeff(A):
    return sum(v<<i for i,v in A.items())

def run_projection(n,S,known,A,B,U,p):
    """Solve all bit equations of each exterior run by one odd modular division."""
    ext=mask(n)^S
    source=supports(S,n,A)|(S&mask(n-p) if U else 0)
    destination=supports(S,n,B);cap=1+sum(map(abs,A.values()))+sum(map(abs,B.values()))
    segments=[(i,mask(w),pow(coeff(B),-1,1<<w)) for i,w in runs(ext)]
    result=set()
    for fill in subs(source):
        x=known|fill;top=(U*x<<p)&mask(n)
        states=set(subs(destination))
        for i,m,inv in segments:
            local=sum(c*(((x<<j)>>i)&m) for j,c in A.items())+((top>>i)&m)
            carries=(0,) if i==0 else range(-cap,min(cap+1,-cap+m+1))
            next_states=set()
            for w in states:
                offset=sum(c*(((w<<j)>>i)&m) for j,c in B.items())
                next_states.update(w|(((local+carry-offset)*inv&m)<<i) for carry in carries)
            states=next_states
        result.update(w&ext for w in states)
    return result

def middle_labels(words,ext,b,offsets):
    labels=set()
    for w in words:
        y=arm=w&ext
        while arm:
            arm=(arm>>b)&ext
            y^=arm
        labels.update(y^d for d in offsets)
    return labels

def instance(n,mode):
    rng=Random(17913+2*n+mode); P=1<<n; a=(30*n+32)//64; b=(27*n+32)//64
    I=rng.getrandbits(n)|1; G=rng.getrandbits(n)
    if mode==0:
        # Both the ratio and its reciprocal have a dense low prefix.
        A={0:3,n//2:-1}; B={0:5,n-2:1}; p=n
        J=coeff(A)*pow(coeff(B),-1,P)%P
    elif mode==2:
        d=2*(n//4);p=n; A={0:3};B={0:-1,d:1}
        J=3*pow(mask(d),-1,P)%P
        assert pow(J,-1,P)==mask(d)//3
    else:
        d=max(2,2*((19*n+64)//128))
        R=mask(d)//3
        H=3 if n%2 else 5
        A={0:-1,d:1}; B={0:-3*H,b:3}; p=2*b
        jl=R*pow((1<<b)-H,-1,1<<p)% (1<<p)
        J=jl | (rng.getrandbits(n-p)<<p)
        assert ((J*((1<<b)-H)-R)&mask(p))==0
    diff=(coeff(B)*J-coeff(A))%P
    assert not diff&mask(p)
    U=diff>>p
    return a,b,I,G,J,A,B,p,U,rng

def full(n,mode):
    a,b,I,G,J,A,B,p,U,rng=instance(n,mode)
    P=1<<n;m=P-1;K1=pow(I,-1,P);K2=pow(J,-1,P)
    F=lambda x: mix(x,K1,K2,n,a,b)
    back=lambda x: invshift((I*invshift((J*x)&m,b,n))&m,a,n)
    k=max(2,n//5)
    S=mask(k) if mode==0 else (mask(k-1)|(1<<(b+1)))
    if n==64: S=3|(1<<(b+1))
    k=S.bit_count(); ext=m^S
    # T is a unitriangular binary map. Both S and its quotient have full rank.
    def obs(x):
        return (x^((x<<1)&(S|(ext&(ext<<1)))))&m
    seed=rng.getrandbits(n); target=obs(F(seed))^F(seed+G)
    if n<64 and (n+mode)%4==0: target=rng.getrandbits(n)
    outer=ext; fixed=0
    if n==64:
        outer=sum(1<<i for i in rng.sample(list(bits(ext)),10));fixed=F(seed)&~(outer|S)
    expected=set()
    if n<64:
        for lo in range(0,P,1<<17):
            u=np.arange(lo,min(P,lo+(1<<17)),dtype=np.uint64)
            expected.update(map(int,u[(obs(F(u))^F(u+G))==target]))
    holes=np.array(list(subs(S)),dtype=np.uint64)
    rays=[(I<<i,mask(w)) for i,w in runs(S)]
    if n<64:
        table=Packed(P,1<<(n-a),2*mask(n-a),rays)
        centers=list(table.neighbors); ix={v:i for i,v in enumerate(centers)}
        addresses=np.array([ix[z] for z in table.owner])
        lanes=(len(centers)+63)//64
        left=np.zeros((len(centers),lanes),dtype=np.uint64); right=left.copy()
        for c,i in ix.items():
            right[i,i//64]=np.uint64(1)<<np.uint64(i%64)
            for d in table.neighbors[c]:
                j=ix[d]; left[i,j//64]|=np.uint64(1)<<np.uint64(j%64)
    else:
        # At native width the finite slice is cheaper to report by direct exact ray intervals.
        offsets={0}
        for v,r in rays:
            offsets={(d+j*v)%P for d in offsets for j in range(-r,r+1)}
        W=2*mask(n-a)
    found=set(); live=0; checks=0
    count=1<<outer.bit_count()
    for lo in range(0,count,2048):
        X=scatter(np.arange(lo,min(lo+2048,count),dtype=np.uint64),list(bits(outer))) | fixed
        x=X[:,None] | holes
        y=obs(x)^target
        assert np.all((y&ext)==(y[:,:1]&ext))
        ac=invshift(J*x&m,b,n)&ext; bc=invshift(J*y&m,b,n)&ext
        if n<64:
            ixL=addresses[((ac*I)&m)>>(n-a)]; ixH=addresses[((bc*I-G)&m)>>(n-a)]
            ls=np.bitwise_or.reduce(left[ixL],axis=1);rs=np.bitwise_or.reduce(right[ixH],axis=1)
            passed=np.any(ls&rs,axis=1)
        else:
            passed=np.array([any(near(I*(int(v)-int(u))-G-d,P)<=W
                             for u in ul for v in vr for d in offsets) for ul,vr in zip(ac,bc)])
            ref=(back(y)-G)&m
            expected.update(map(int,ref[F(ref)==x]))
        live+=int(passed.sum()); x,y=x[passed],y[passed]; checks+=x.size
        u=back(x);found.update(map(int,u[F(u+G)==y]))
    assert found==expected
    return n,mode,k,count*(1<<k),live,checks,len(found)

def kernel(vectors, projection):
    piv={}; ker=[]
    for v in vectors:
        image=projection(v); move=v
        while image:
            j=image.bit_length()-1
            if j not in piv: piv[j]=(image,move);break
            w,z=piv[j]; image^=w;move^=z
        if not image and move: ker.append(move)
    return ker

def extend(basis,items):
    added=[]
    for move in items:
        v=move
        while v:
            j=v.bit_length()-1
            if j not in basis:
                basis[j]=v;added.append(move);break
            v^=basis[j]
    return added

def span(cols):
    out=[0]
    for v in cols:out+=[w^v for w in out]
    return out

def projected(n,S,base,cols,anchor,neighbors,tag,finish):
    m=mask(n); ext=m^S
    L=lambda z:(z>>n)&ext
    R=lambda z:z&ext
    C=kernel(cols,lambda z:(L(z)<<n)|R(z))
    B={};extend(B,C)
    left=extend(B,kernel(cols,R));right=extend(B,kernel(cols,L))
    outer=extend(B,cols)
    shared=span(C);la=span(left);rb=span(right); expanded=0;probes=0
    for q in span(outer):
        z=base^q; buckets=defaultdict(set)
        for dv in rb:
            for code in {tag(a,True) for a in anchor(R(z^dv))}: buckets[code].add(dv)
        for du in la:
            hits=set()
            for code in {tag(a,False) for a in anchor(L(z^du))}:
                for t in neighbors(code):
                    probes+=1;hits.update(buckets.get(t,()))
                    if len(hits)==len(rb):break
                if len(hits)==len(rb):break
            for dv in hits:
                for dc in shared:
                    v=z^du^dv^dc; finish(v>>n,v&m);expanded+=1
    return probes,expanded

def generic(n,mode):
    a,b,I,G,J,A,B,p,U,rng=instance(n,mode)
    P=1<<n;m=P-1;S=3|(1<<(b+1));ext=m^S
    K1,K2=pow(I,-1,P),pow(J,-1,P)
    F=lambda x:mix(x,K1,K2,n,a,b)
    inv=lambda x:undo((I*undo(J*x&m,b))&m,a)
    seed=rng.getrandbits(n)
    pairs=affine(n,S,F(seed),F(seed+G),rng,False)
    zs=[(x<<n)|y for x,y in pairs];base=zs[0]
    cols=extend({},[v^base for v in zs])
    offsets=xor_cut(n,S,0,b,True)
    @lru_cache(maxsize=None)
    def anchor(x):
        words=run_projection(n,S,x,A,B,U,p)
        if n==12:assert words==circuit(n,S,x,A,B,U,p,True)
        res=middle_labels(words,ext,b,offsets)
        if n==12:assert res==set().union(*(xor_cut(n,S,w,b,True) for w in words))
        actual={undo(J*(x|d)&m,b)&ext for d in subs(S)}
        assert actual<=res
        return res
    rays=[(I<<i,mask(w)) for i,w in runs(S)]
    if n<64:
        table=Packed(P,1<<(n-a),2*mask(n-a),rays)
        tag=lambda a,right:table.address(I*a-(G if right else 0))
        nearbys=lambda k:table.neighbors[k]
    else:
        # Hash a coarse interval at the native noise scale, probing real ray translations.
        step=1<<(n-a);Q=P//step;off={0}
        for v,r in rays:off={(x+j*v)%P for x in off for j in range(-r,r+1)}
        tag=lambda a,right:((I*a-(G if right else 0))%P)//step
        neig={(z//step+d)%Q for z in off for d in range(-3,4)}
        nearbys=lambda k:((k+d)%Q for d in neig)
    found=set()
    def finish(x,y):
        u=inv(x)
        if F(u+G)==y:
            assert u not in found
            found.add(u)
    probes,exp=projected(n,S,base,cols,anchor,nearbys,tag,finish)
    ref={(inv(y)-G)&m for x,y in pairs if F(inv(y)-G)==x}
    assert ref==found and seed in found
    return n,mode,len(pairs),probes,exp,len(found)

def rational_seeds(n,K1,K2,G,left,right,target,A,B,p,S=None):
    """Column-form observation; signed coefficient dictionaries satisfy B*J=A mod 2^p."""
    from certificates import phase
    a,b=(30*n+32)//64,(27*n+32)//64;P=1<<n;m=P-1
    J=pow(K2,-1,P);I=pow(K1,-1,P)
    correction=(coeff(B)*J-coeff(A))%P
    if correction&mask(p) or not (A[0]&B[0]&1):raise ValueError('invalid rational certificate')
    U=correction>>p
    if S is None:S=phase(n,[*A,*B,b],a,3*n-p)[3]
    piv={};cols=[]
    for j,syndrome in enumerate([*right,*left]):
        move=1<<j;v=syndrome
        while v:
            k=v.bit_length()-1
            if k not in piv:piv[k]=(v,move);break
            row,direction=piv[k];v^=row;move^=direction
        if not v:cols.append(move)
    if len(piv)!=n:raise ValueError('observation must have row rank n')
    base=0;v=target
    while v:
        row,direction=piv[v.bit_length()-1];v^=row;base^=direction
    ext=m^S
    leakx=supports(S,n,A)|(S&mask(n-p) if U else 0)
    leakw=supports(S,n,B);shiftleak=supports(S,n,[-b])
    cap=1+sum(map(abs,A.values()))+sum(map(abs,B.values()))
    bound=leakx.bit_count()+leakw.bit_count()+shiftleak.bit_count()+sum(1 for _ in runs(ext))*(2*cap+1).bit_length()
    offsets=xor_cut(n,S,0,b,True)
    @lru_cache(maxsize=None)
    def anchor(x):
        if S.bit_count()<=bound:
            return {undo(J*(x|d)&m,b)&ext for d in subs(S)}
        return middle_labels(run_projection(n,S,x,A,B,U,p),ext,b,offsets)
    packed=Packed(P,1<<(n-a),2*mask(n-a),[(I<<i,mask(w)) for i,w in runs(S)])
    answers=[]
    def finish(x,y):
        u=undo(I*undo(J*x&m,b)&m,a)
        if mix(u+G,K1,K2,n,a,b)==y:answers.append(u)
    tag=lambda y,right_side:packed.address(I*y-(G if right_side else 0))
    projected(n,S,base,cols,anchor,lambda k:packed.neighbors[k],tag,finish)
    return sorted(answers)

def inputcheck(n,mode):
    a,b,I,G,J,A,B,p,U,rng=instance(n,mode)
    P=1<<n;m=P-1;K1,K2=pow(I,-1,P),pow(J,-1,P)
    def basis():
        cols=[1<<i for i in range(n)]
        for _ in range(6*n):
            i,j=rng.sample(range(n),2);cols[i]^=cols[j]
        return cols
    L,H=basis(),basis()
    if mode==1:
        L=[z&mask(n//2) for z in L];H=[z&(m^mask(n//2)) for z in H]
    def syn(x,cols):
        val=0
        for j in bits(x):val^=cols[j]
        return val
    F=lambda u:mix(u,K1,K2,n,a,b)
    seed=rng.getrandbits(n);target=syn(F(seed),L)^syn(F(seed+G),H)
    if mode==2:target=rng.getrandbits(n)
    out=rational_seeds(n,K1,K2,G,L,H,target,A,B,p)
    ref=[u for u in range(P) if syn(F(u),L)^syn(F(u+G),H)==target]
    assert out==ref
    return n,mode,P,len(ref)

if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('mode',choices=['full','generic','inputcheck'])
    arg.add_argument('widths',type=int,nargs='*');args=arg.parse_args()
    if args.mode=='inputcheck':
        print('n,mode,reference_points,answers',flush=True)
        for n in args.widths or [12,13,14]:
            for i in range(3):print(*inputcheck(n,i),sep=',',flush=True)
        sys.exit(0)
    fn=full if args.mode=='full' else generic
    print('n,mode,hole_bits,reference_points,live_exteriors,expanded,answers' if fn==full else
          'n,mode,reference_points,index_probes,expanded,answers',flush=True)
    for n in args.widths or [*range(12,25),64]:
        for case in ((0,1,2) if fn==full else (0,1)):print(*fn(n,case),sep=',',flush=True)
