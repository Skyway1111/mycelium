"""Exact short-key chart, all-seed solver checks and transfer/entropy certificates."""
from collections import defaultdict
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import importlib.util
import sys

WAVES=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('previous_stride',WAVES/'xsetseed_astra_w16_extremal/stride.py')
prev=importlib.util.module_from_spec(spec)
spec.loader.exec_module(prev)
sys.path.insert(0,str(WAVES/'xsetseed_astra_w3_lll'))
from lattice import lll


def shift(v,s):
    return v ^ (v>>s)


def undo(v,s):
    step=s
    while v>>step:
        v ^= v>>step
        step *= 2
    return v


def project(z, start, size):
    return (z>>start)&((1<<size)-1)


def remove(z,start,size):
    return (z&((1<<start)-1)) | (z>>(start+size)<<start)


def insert(z,x,start,size):
    return (z&((1<<start)-1)) | (x<<start) | (z>>start<<(start+size))


def rectangle_relation(n,k,q,first,G):
    a=(30*n+32)//64
    b=(27*n+32)//64
    ell=n-k-2*b
    d=n-2*a
    p=a+q
    assert 0<=d<=q<a and ell+k+b<=p<=n-k and q<b
    def B(y):
        u=project(y,ell+b,k)
        return remove((y%2**p)^(u<<ell),ell+b,k)
    def C(y):
        return remove(y%2**q,ell,k)
    lowmask=2**d-1
    bottom=set()
    for x in range(2**d):
        for v in range(2**d):
            for c in range(2):
                z=(((x^v)+G)^ (v+(G>>a)+c)) & lowmask
                bottom.add((x,z))
    relation=set()
    width=q-d
    mask=2**width-1
    for high in range(2**(p-d)):
        v0=high&mask
        v1=(high>>a)&mask
        for c,e in product(range(2),repeat=2):
            z=(((v0^v1)+(G>>d)+c) ^ (v1+(G>>(a+d))+e))&mask
            for x,Z in bottom:
                relation.add((B(first*((high<<d)+x)),C(first*((z<<d)+Z))))
    return B,C,relation


def raw_bands(n,k,q,single=False):
    b=(27*n+32)//64
    bits=n-k
    start0,end0=bits-q,n-b
    start1,end1=b+q,2*b
    if single:
        start0=bits-b
        start1=end1
    assert bits-b<=start0<=end0<=start1<=end1<=bits
    w0,w1=end0-start0,end1-start1
    assert w0+w1==k
    def split(word):
        lo=project(word,start0,w0)
        hi=project(word,start1,w1)
        return remove(remove(word,start1,w1),start0,w0),lo+(hi<<w0)
    def join(group,digit):
        return insert(insert(group,digit%(1<<w0),start0,w0),digit>>w0,start1,w1)
    return split,join


def test_chart(n,k,q,residue=None,single=False):
    a,b=(30*n+32)//64,(27*n+32)//64
    bits=n-k
    m=2**bits
    mask=2**n-1
    G=sum(1<<i for i in range(0,n,2))
    E=bits-(n-2*b)
    I=1+(1<<(n-2*b))+(1<<E)
    K1=pow(I,-1,2**n)
    K2=1+((2**k-1)<<bits)
    if residue is not None:
        J=(0b101101 << (b if single else q))+residue
        K2=pow(J,-1,2**n)
        split,join=raw_bands(n,k,q,single)
    inv2=pow(K2,-1,2**n)
    ell=bits-2*b
    co=(2**k-1)*((1<<ell)+(1<<(ell+b)))
    B,C,R=rectangle_relation(n,k,q,K1,G)
    def forward(u):
        return K2*shift(K1*shift(u&mask,a)&mask,b)&mask
    def invert(x):
        return undo(I*undo(inv2*x&mask,b)&mask,a)
    def coords(x):
        if residue is not None:
            return (*split(x%m),x>>bits)
        raw=undo(x%m,b)
        return remove(raw,q,k),project(raw,q,k),x>>bits
    def block_word(group,digit):
        if residue is not None:
            x=join(group,digit)
            return x,undo((inv2*x)%m,b)
        y=insert(group,digit,q,k)
        return shift(y,b),y
    def obs(x,y):
        a0,a1,a2=coords(x)
        b0,b1,b2=coords(y)
        return (a0^b0,a1^b2,a2^b1)
    # The images of the n unit words on each side have full binary rank.
    for side in range(2):
        piv={}
        for i in range(n):
            b0,b1,b2=obs(1<<i,0) if side==0 else obs(0,1<<i)
            v=(b0<<(2*k))+(b1<<k)+b2
            while v and v.bit_length() in piv:
                v^=piv[v.bit_length()]
            assert v
            piv[v.bit_length()]=v
    ylist=[K1*shift(u,a)&mask for u in range(2**n)]
    exact={(B(ylist[u]),C(ylist[(u+G)&mask])) for u in range(2**n)}
    assert exact<=R
    width=[2*(2**(n-a)-1),2**k-1,2**k-1]
    basis=[[1,(I<<ell)%m,(I<<(ell+b))%m],[0,m,0],[0,0,m]]
    reduced=lll([[x*w for x,w in zip(v,width)] for v in basis])
    offsets=[min(bits,(sum(map(abs,v))-1).bit_length()) for v in reduced]
    periods=[m>>t for t in offsets]
    def address(v):
        return tuple((v*(row[0]//width[0])%m)>>t for row,t in zip(reduced,offsets))
    def near(c,d):
        return all(min((x-y)%p,(y-x)%p)<=1 for x,y,p in zip(c,d,periods))
    forward_words=[forward(u) for u in range(2**n)]
    targets=[(0,0,0),obs(forward_words[17],forward_words[(17+G)&mask])]
    results=[]
    for target in targets:
        t,h1,h2=target
        found=set()
        triangles=active=probes=leaves=cover=0
        short_cap=1 if residue is None else (abs(residue)+1)**(1 if single else 2)
        for block in range(2**(n-2*k)):
            left=defaultdict(lambda:defaultdict(list))
            right=defaultdict(list)
            for i in range(2**k):
                x,y=block_word(block,i)
                left[address(I*(y&~co))][B(y)].append((i,x))
                v,z=block_word(block^t,i)
                right[address(I*(z&~co)-G)].append((i,v,C(z)))
            assert len({z for l in right.values() for i,w,z in l})<=short_cap
            for cell,rows in left.items():
                rw=defaultdict(list)
                for rc,entries in right.items():
                    if near(cell,rc):
                        for j,y,C0 in entries:
                            rw[C0].append((j,y))
                for B0,ls in rows.items():
                    hits=sum((B0,C0) in exact for C0 in rw)
                    triangles+=hits
                    active+=int(hits>0)
                    cover+=len(rw)*int(hits>0)
                    for C0,rs in rw.items():
                        probes+=1
                        if (B0,C0) not in R:
                            continue
                        for i,x in ls:
                            for j,y in rs:
                                u=invert(x|((h2^j)<<bits))
                                leaves+=1
                                if forward_words[(u+G)&mask]==(y|((h1^i)<<bits)):
                                    assert u not in found
                                    found.add(u)
        expected={u for u,x in enumerate(forward_words) if obs(x,forward_words[(u+G)&mask])==target}
        assert found==expected and triangles<=cover<=short_cap*triangles
        assert active<=triangles<=probes<=short_cap*2**bits
        if residue is None:
            assert active==triangles==cover
        results.append((triangles,probes,leaves,len(found)))
    return len(exact),len(R),results


def native_raw_blocks():
    from random import Random
    n,k,q=64,8,23
    b=27
    bits=n-k
    mask=(1<<bits)-1
    ell=bits-2*b
    rng=Random(1717)
    for single in (False,True):
        split,join=raw_bands(n,k,q,single)
        precision=b if single else q
        for j in (1,-1,3,-5,7):
            maximum=0
            for _ in range(64):
                J=j+(rng.getrandbits(n-precision)<<precision)
                group=rng.getrandbits(n-2*k)
                keys=set()
                for digit in range(1<<k):
                    x=join(group,digit)
                    assert split(x)==(group,digit)
                    y=undo(J*x&mask,b)
                    keys.add(remove(y%(1<<q),ell,k))
                maximum=max(maximum,len(keys))
            cap=(abs(j)+1)**(1 if single else 2)
            assert maximum<=cap
            print('native precision, inverse residue, block maximum, proved cap:',precision,j,maximum,cap)



def entropy_cost(w,v):
    return v*prev.binary_log(w/v)[1]+(w-v)*prev.binary_log(w/(w-v))[1]


def certify():
    lam=prev.root_interval([-4,-2,0,-3,1],3,4)
    gamma=[prev.binary_log(x)[i]-1 for i,x in enumerate(lam)]
    kmin,kmax=(64-8*gamma[1])/7,(64-8*gamma[0])/7
    qmin,qmax=(4+5*kmin)/2,(4+5*kmax)/2
    counts=prev.blocks((8,384))
    bottom=prev.bottom_block(384)
    eta=5-prev.binary_log(counts[384])[1]/384
    theta=3-prev.binary_log(bottom)[1]/384
    H=eta*(kmin-3)+theta*(10-kmax)
    upper_H=(5-prev.binary_log(counts[384])[0]/384)*(kmax-3)+(3-prev.binary_log(bottom)[0]/384)*(10-kmin)
    assert upper_H<qmin-10-kmax
    lower=34+4*kmin-qmax+2*H
    m=4*kmin-30
    mu=prev.root_interval([-4,13,-11,1],9,10)
    gmax=prev.binary_log(mu[1])[1]/2-1
    assert 64-kmin+4*(gmax-gamma[0])<F(55354905,10**6)
    assert 64-kmin<F(55680742,10**6)
    assert 64-kmin+F(4,5)<F(56480742,10**6)
    assert eta>F(65818,100000) and theta>F(49177,100000)
    assert lower>F(53134113,10**6)
    print('transfer eta,theta,H,packing,records (floored millionths):',
          [int(10**6*x) for x in (eta,theta,H,lower,64-kmax+eta*m,64-kmax+3*eta)])
    for L,v,aligned,space in [
        (F(5,4),F(51,200),False,m),
        (F(3),F(28,1000),True,m),
        (F(3),F(1,5),True,F(177,40)),
        (F(5,4),F(3,10),True,m)]:
        loss=entropy_cost(qmax-10-L,v)+(0 if aligned else v)
        assert loss<space-L
        exponent=64-kmax+eta*L-max(0,space-m)
        assert exponent>F(113,2)
        print('length, extra, aligned, certified record millionths:',L,v,aligned,int(10**6*exponent))


if __name__=='__main__':
    for case in ((12,2,4),(15,2,5),(17,2,6)):
        print('chart',case,test_chart(*case),flush=True)
    for args in ((15,2,5,1),(17,2,6,-3),(15,2,5,3,True)):
        print('raw chart',args,test_chart(*args),flush=True)
    native_raw_blocks()
    certify()
