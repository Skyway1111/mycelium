import json
import math
import random
from pathlib import Path
from contractions import *


def lin(rows,x):
    return sum(((x&r).bit_count()&1)<<i for i,r in enumerate(rows))


def invert(rows):
    n=len(rows)
    adj=[r|(1<<(n+i)) for i,r in enumerate(rows)]
    for i in range(n):
        j=next(j for j in range(i,n) if adj[j]>>i&1)
        adj[i],adj[j]=adj[j],adj[i]
        for j in range(n):
            if i!=j and adj[j]>>i&1:adj[j]^=adj[i]
    return [v>>n for v in adj]


def vectorlin(rows,x):
    out=np.zeros_like(x)
    for i,row in enumerate(rows):
        out|=(np.bitwise_count(x&np.uint64(row)).astype(np.uint64)&1)<<i
    return out


def chart(n):
    m=n//2
    lo=(1<<m)-1
    rnd=random.Random(9012133+n)
    while True:
        B=independent(rnd,n,n)
        if len(basis([v>>m for v in B[:m]]))==m and len(basis([v&lo for v in B[m:]]))==m:break
    inv=invert([v>>m for v in B[:m]])
    fixed=20 if n==64 else 0
    L=automaton(n,n<64)
    st,l,h=start(n,L,fixed)
    _,w,v=labels(L,fixed,m,st,l,h)
    xl=w*np.uint64(K2)&np.uint64(lo)
    xh=v*np.uint64(K2)&np.uint64(lo)
    hhi=vectorlin(inv,xl^vectorlin(B[:m],xh))
    hfull=xh|(hhi<<m)
    lfull=vectorlin(B,hfull)
    assert np.array_equal(lfull&np.uint64(lo),xl)
    n_images=len(np.unique(hhi|((lfull>>m)<<m)))
    assert n_images==len(w)
    original,_,_=inputs(n)
    return dict(n=n,fixed=fixed,size=len(w),hhi_images=len(np.unique(hhi)),both_images=n_images,
                matrix=[hex(q) for q in B],
                original_B01=len(basis([v>>m for v in original[:m]])),
                original_B10=len(basis([v&lo for v in original[m:]])))


def zero(n):
    a,b=(30*n+32)//64,(27*n+32)//64
    rng=random.Random(91283+n)
    while True:
        z=rng.getrandbits(n)
        A=[z,z^1]
        if len(basis(A))!=2:continue
        while len(A)<n:
            v=rng.getrandbits(n)
            if len(basis([*A,v]))>len(A):A.append(v)
        T=[0,*independent(rng,n,n-1)]
        # Transform canonical rows by the invertible left matrix A.
        H=[sumxor(T[i] for i in range(n) if v>>i&1) for v in A]
        if min(v.bit_count() for v in A+H)>=max(2,n//5):break
    assert A[0]^A[1]==1 and H[0]==H[1]
    def f(u):
        mask=(1<<n)-1
        u &= mask
        y=K1*(u^(u>>a))&mask
        return K2*(y^(y>>b))&mask
    tests=0
    for j in (range(1<<(n-b-1)) if n<64 else [rng.getrandbits(n-b-1) for _ in range(4096)]):
        v=j<<(b+1)
        u=v
        for i in range(a,n,a):u^=v>>i
        xl,xh=f(u),f(u+G)
        assert not (((lin(A[:2],xl)^lin(H[:2],xh)).bit_count())&1)
        tests+=1
    return dict(n=n,free=n-b-1,checked=tests,left=A,right=H,target=1)


def zero_two_invertible(n):
    a,b=(30*n+32)//64,(27*n+32)//64
    # At a mismatch between the incoming carry and G_i, choose u_i to
    # match the next column of G. Other input bits leave the carry fixed.
    witness=0
    carry=0
    rows=[]
    for i in range(a+b):
        if carry!=(G>>i&1):
            carry=G>>(i+1)&1
            rows.append(1<<i)
            witness|=carry<<i
    rows += [(1<<i)|(1<<(a+i)) for i in range(b+1)]
    rank=len(basis(rows))
    # Solve homogeneous equations by eliminating each pivot from all other rows.
    R=list(basis(rows).values())
    for i in sorted([v.bit_length()-1 for v in R]):
        pivot=next(v for v in R if v.bit_length()-1==i)
        R=[v^pivot if v!=pivot and v>>i&1 else v for v in R]
    piv={v.bit_length()-1 for v in R}
    dirs=[]
    for i in range(n):
        if i not in piv:
            v=(1<<i)|sum(1<<(w.bit_length()-1) for w in R if w>>i&1)
            assert all((v&eq).bit_count()%2==0 for eq in rows)
            dirs.append(v)
    rng=random.Random(378931+n)
    while True:
        A=[rng.getrandbits(n)]
        A.append(A[0]^1)
        if len(basis(A))!=2:continue
        B=[1]
        while len(B)<n:
            q=rng.getrandbits(n)
            if len(basis([*B,q]))>len(B):B.append(q)
        while len(A)<n:
            q=rng.getrandbits(n)
            if len(basis([*A,q]))>len(A):A.append(q)
        H=[sumxor(B[i] for i in range(n) if u>>i&1) for u in A]
        if min(v.bit_count() for v in A+H)>=max(2,n//5):break
    assert A[0]^A[1]==H[0]^H[1]==1 and len(basis(H))==n
    def low(u):
        u%=1<<n
        y=K1*(u^(u>>a))% (1<<n)
        return (y^(y>>b))&1
    val=low(witness)^low(witness+G)
    u=witness
    for j in range(1<<len(dirs)):
        if j:u^=dirs[(j&-j).bit_length()-1]
        assert (low(u)^low(u+G))==val
    return dict(n=n,free=n-rank,raw_directions=dirs,base=witness,rhs=1-val,witness_parity=val,left=A,right=H)


def sumxor(xs):
    v=0
    for x in xs:v^=x
    return v


if __name__=='__main__':
    cases=[]
    for n in (12,16,20,24,64):
        cases.append(dict(n=n,chart=chart(n),zero=zero(n),two_halves=zero_two_invertible(n)))
    Path('certificates.json').write_text(json.dumps(cases,indent=1)+'\n')
    print([(x['n'],x['chart']['hhi_images'],x['chart']['both_images'],x['zero']['free']) for x in cases])
