"""Scalable physical gadgets and native mixed-derivative certificates."""
import argparse
import csv
import random
import sys
from census import parameters, census, cube, K1, K2
from cells import matrix, insert


def undo(x,s):
    t=x>>s
    while t:
        x^=t
        t>>=s
    return x


def stride(n,base,free):
    c=g=0
    for i in range(n):
        pin=1^(free>>i&1)
        g|=(c^pin)<<i
        if pin: c=base>>i&1
    return g


def shift(x,s):
    return x^(x>>s)


def f(n,a,b,k1,k2,u):
    mask=(1<<n)-1
    y=k1*shift(u&mask,a)&mask
    return k2*shift(y,b)&mask


def disjoint(m,limit=9):
    n,a,b=64*m,30*m,27*m
    r=4*m-3
    mask=(1<<n)-1
    limb=1<<a
    k1=limb**2-limb+1
    k2=1+(1<<(n-1))
    bias=1<<(r+1)
    v0=(bias+1)*limb+bias*limb**2
    base=undo(v0,a)
    free=2*((1<<r)-1)*(limb+limb**2)
    g=stride(n,base,free)
    assert not base&free and g&1
    def middle(u):return undo((k2*f(n,a,b,k1,k2,u))&mask,b)
    const=middle(base+g)&1
    delta0=(middle(base+g)-middle(base))&mask
    rng=random.Random(717+n)
    size=1<<r
    all_pairs=r<=limit
    X=range(size) if all_pairs else [0,size-1]+[rng.randrange(size) for _ in range(48)]
    rank={}
    for x in X:
        row=0
        Y=range(size) if all_pairs else [0,size-1]+[rng.randrange(size) for _ in range(48)]
        for y in Y:
            u=base+2*(x*limb+y*limb**2)
            assert (u^((u+g)&mask))==(mask^free)
            vl=shift(u,a)
            assert vl==v0+2*(x+(x^y)*limb+y*limb**2)
            ml,mh=middle(u),middle(u+g)
            assert ((mh-ml)&mask)==((delta0-4*k1*x)&mask)
            value=((ml>>(2*a+r+2))^mh^const)&1
            assert value==int(x&y==0)
            if all_pairs: row|=value<<y
        if all_pairs: insert(rank,row)
    if all_pairs: assert len(rank)==size
    return r,size**2 if all_pairs else len(X)*len(Y),len(rank) if all_pairs else '-'


def comparison(n):
    a,b,_=parameters(n,'alt')
    r=max(1,(a-1)//2)
    h=r+1
    small=(1<<r)-1
    mask=(1<<n)-1
    free=small|(small<<h)
    g=mask^free
    k1=(1-(1<<h))&mask
    k2=1+(1<<(n-1))
    def middle(u):return undo((k2*f(n,a,b,k1,k2,u))&mask,b)
    rng=random.Random(893+n)
    chosen=range(1<<r) if r<=7 else [0,small]+[rng.randrange(1<<r) for _ in range(90)]
    delta0=middle(g)
    for x in chosen:
        for y in chosen:
            u=x|(y<<h)
            yl,yh=middle(u),middle(u+g)
            assert (u^((u+g)&mask))==g
            assert ((yl>>(h+r))&1)==(y<x)
            assert ((yh^delta0)>>r&1)==0
            assert ((yh-yl)&mask)==((delta0-2*k1*u)&mask)


def extra(n):
    a,b,_=parameters(n,'alt')
    mask=(1<<n)-1
    # A single real carry trace with the full coarse support.
    g=((1<<a)-1)<<a | 1
    free=mask^g
    port=b+(n-b)//2
    rng=random.Random(5491+n)
    z=0
    for target in range(1,min(1<<min(12,free.bit_count()),4096)):
        u=z if n<=24 else rng.getrandbits(n)&free
        delta=(shift(u+g,a)-shift(u,a))&mask
        d0=shift(g,a)
        code=(u&((1<<a)-1))|((u>>(2*a))<<a)
        assert delta==(d0-2*code)&mask
        assert ((u+g)^u)==g
        assert ((d0-delta)&((1<<port)-1))==2*code
        z=(z-free)&free
    # A row with all nonempty ANF monomials at a saddle-sized dimension.
    d=min(b-1,round(.314*n))
    free=((1<<d)-1)<<1
    g=mask^free
    k1=1+(1<<(n-1))
    for z in [0,(1<<d)-1]+[rng.getrandbits(d) for _ in range(100)]:
        xl=f(n,a,b,k1,mask,2*z)
        xh=f(n,a,b,k1,mask,2*z+g)
        assert xl>>(d+1)&1==bool(z)
        assert xh&1==f(n,a,b,k1,mask,g)&1


def big_stars():
    n=64; mask=(1<<n)-1
    rng=random.Random(944+n)
    ml,mh=matrix(n,rng),matrix(n,rng)
    def lookup(rows):
        return [[sum((((k<<j)&row).bit_count()&1)<<i for i,row in enumerate(rows)) for k in range(256)] for j in range(0,n,8)]
    left,right=lookup(ml),lookup(mh)
    yield 'n stride d rep base free min_star quads'.split()
    for family,ds in [('prod',(28,30,33)),('alt',(20,21))]:
        a,b,g=parameters(n,family)
        hist=census(n,g)
        def syndrome(u):
            x,h=f(n,a,b,K1,K2,u),f(n,a,b,K1,K2,u+g)
            s=0
            for j in range(8):
                s^=left[j][x&255]^right[j][h&255]
                x>>=8;h>>=8
            return s
        for d in ds:
            for rep in range(2):
                rng=random.Random(9871*d+rep)
                base,free=cube(n,g,d,rng.randrange(hist[d]))
                first=free&-free
                ranks=[]
                quads=0
                for j in range(n):
                    second=1<<j
                    if not second&free or first==second:continue
                    rank={}
                    for _ in range(384):
                        u=base|(rng.getrandbits(n)&free&~(first|second))
                        insert(rank,syndrome(u)^syndrome(u^first)^syndrome(u^second)^syndrome(u^first^second))
                        quads+=1
                        if len(rank)==n:break
                    ranks.append(len(rank))
                assert min(ranks)==n
                yield n,family,d,rep,hex(base),hex(free),min(ranks),quads


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action', choices=['gadgets','stars'])
    args=p.parse_args()
    if args.action=='stars':
        csv.writer(sys.stdout,lineterminator='\n').writerows(big_stars())
    else:
        for n in [*range(12,25),64,128,192,256,320]:
            comparison(n)
            extra(n)
        for m in (1,2,3,4,5,8):
            print(64*m,*disjoint(m))
        print("comparison, disjointness, dense ANF and coarse support passed")
