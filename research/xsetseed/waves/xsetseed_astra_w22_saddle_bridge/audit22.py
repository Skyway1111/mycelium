"""Exhaustive small transfer, range-count, and matrix checks."""
from fractions import Fraction as F
from functools import cache
from random import Random
from shared import Elim, lin, saddle_dimension, shifts
import correlated
from long_runs import count, strategy


def transfer():
    # The count recurrence and the endpoint-pair recurrence must give the
    # same result before using the count recurrence on millions of lengths.
    v=F(5,4)
    @cache
    def raw(t):
        if t==0:
            return 0
        b=(t-1).bit_length()
        out=v**(2*(t.bit_length()-1)-((t&-t).bit_length()-1))
        for k in range(1,b):
            Q=1<<k
            q,r=divmod(t,Q)
            out=min(out,raw(r)*raw(q+1)+raw(Q-r)*raw(q))
        return out
    @cache
    def endpoints(b,d,c,o):
        Q=1<<b
        t=d+c if o else Q-d-c
        if not t:
            return 0
        best=v**(2*(t.bit_length()-1)-((t&-t).bit_length()-1))
        for k in range(1,b):
            best=min(best,sum(endpoints(k,d% (1<<k),c,z)*endpoints(b-k,d>>k,z,o)
                              for z in (0,1)))
        return best
    @cache
    def policy(b,d,c):
        if b==0:
            return F(1)
        k=1 if c==d&1 or b==1 else 2
        digit=d% (1<<k)+c
        return sum(v**(2*(s.bit_length()-1)-((s&-s).bit_length()-1))*policy(b-k,d>>k,o)
                   for o,s in enumerate(((1<<k)-digit,digit)) if s)
    row=[F(1),(v+2)/2]
    cells=0
    for b in range(1,10):
        Q=1<<b
        for d in range(Q):
            for c in (0,1):
                for o in (0,1):
                    assert endpoints(b,d,c,o)==raw(d+c if o else Q-d-c)
                    cells+=1
        if b>=2:
            row.append((v*row[-1]+(1+v*v)*row[-2])/2)
        assert all(sum(policy(b,d,c) for d in range(Q))/Q==row[-1] for c in (0,1))
    print('endpoint optimality equalities',cells,'exact rational renewal checks',18)


def geometry():
    checks=0
    for Q in (8,16,32):
        for k in range(1,Q,2):
            for off in (-11,0,13):
                for lo,hi in ((0,Q),(2,5),(Q//2,Q)):
                    for a in range(Q):
                        for b in (a+1,Q):
                            assert count(lo,hi,k,off,Q,a,b)==sum(a<=(k*x+off)%Q<b for x in range(lo,hi))
                            checks+=1
    print('signed-offset Euclidean rectangle counts',checks)
    audits=0
    for n in (12,14,17,22,24):
        a,b=shifts(n)
        d=saddle_dimension(n)
        s=n-a+d
        ell=a-d-1
        for k in range(1,128,2):
            for mode in ('list','buckets'):
                G,base,raw,_,seeds,buckets=strategy(n,d,k,ell,mode)
                vals={}
                for R in range(1<<d):
                    u=base|(R<<(n-2*a))
                    y=k*(u^(u>>a))% (1<<n)
                    h=(u+G)% (1<<n)
                    assert (k*(h^(h>>a))-y)% (1<<n)==1<<s
                    if (y>>s)% (1<<ell)==(1<<ell)-1:
                        vals[u]=y% (1<<(s+ell))>>(s-b)
                assert sorted(seeds())==sorted(vals) and set(buckets())==set(vals.values())
                audits+=1
    print('physical chart and occupied quotient comparisons',audits)


def family():
    rng=Random(372256)
    windows=defects=0
    for n in [*range(12,25,2),64,96,128,256]:
        w=n//2
        g=min(max(1,(23*n+64)//128),(w-(3 if w%2 else 0))//2)
        R=correlated.family(n,g,rng)
        E=Elim(R)
        assert not E.kernel
        I=[1<<i for i in range(n)]
        Ri=[E.reduce(v)[1] for v in I]
        for m in (R,Ri):
            assert [v>>(n-g) for v in m[-g:]]==[1<<j for j in range(g)]
            for h in range(g+1):
                rank=len(Elim([(v>>(n-g))% (1<<(g-h)) for v in m[-g:]]).order)
                assert rank==g-h
                defects+=1
        for i in range(n):
            ix=[(i+k)%n for k in range(w)]
            assert len(Elim([I[k] for k in ix]+[R[k] for k in ix]).order)==n
            windows+=1
        q=[[((v>>i)% (1<<w)) for v in R[j:j+w]] for i in (0,w) for j in (0,w)]
        assert all(len(Elim(xs).order)==w for xs in q)
        if n==64:
            print('native normalized quadrant nonzero counts (each out of 1024)',
                  *[sum(v.bit_count() for v in xs) for xs in q])
    print('cyclic half-word windows',windows,'full crossed-minor ranks',defects)



def affine_partition():
    from affine22 import chart
    count0=0
    for n in (12,15,18):
        a,_=shifts(n)
        d=saddle_dimension(n)
        i,j=n-2*a,n-a
        s=j+d
        m=n-s
        bits=((1<<d)-1)<<i
        full=bits|(bits<<a)
        for k in (1,3,7):
            seen=set()
            step,root,_=chart(n,d,k)
            for pin in range(1<<d):
                G,base,axes=chart(n,d,k,pin)
                assert (G,base,axes)==chart(n,d,k+(1<<m),pin) and G==step
                for R in range(1<<d):
                    u=base^lin(axes,R)
                    y=u^(u>>a)
                    h=(u+G)% (1<<n)
                    assert not (u^root)&~full and u not in seen
                    assert y>>i & ((1<<d)-1)==pin and y>>j & ((1<<d)-1)==R
                    assert k*((h^(h>>a))-y)% (1<<n)==1<<s
                    seen.add(u)
            assert len(seen)==1<<(2*d)
            count0+=len(seen)
    print('raw parent vertices covered exactly once by XOR pins',count0)

if __name__=='__main__':
    transfer()
    geometry()
    family()
    affine_partition()
