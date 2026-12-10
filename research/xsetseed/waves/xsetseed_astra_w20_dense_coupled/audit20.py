"""Finite rank, complete additive-anchor and paired-trace certificates."""
from random import Random
from common import Elim, band, invshift, lin, saddle_dimension, shifts
from chain import instance
from rotation import axes, block_family


def ranks():
    rng=Random(230020)
    windows=prefixes=0
    for n in list(range(12,25))+[64,97,128]:
        w=n//2
        identity=[1<<i for i in range(n)]
        mats=[[1<<((i+w)%n) for i in range(n)]]
        if n%2==0:
            def unit(up):
                return [(1<<i)|(rng.getrandbits(w)&(band(0,i) if up else band(i+1,w))) for i in range(w)]
            A0,A1,B0,B1=unit(False),unit(True),unit(True),unit(False)
            A,B=[lin(A0,x) for x in A1],[lin(B0,x) for x in B1]
            E=[rng.getrandbits(w-max(1,n//7)) for _ in range(w)]
            mats.append(block_family(A,B,E))
        for R in mats:
            assert not Elim(R).kernel
            for i in range(n-w+1):
                assert not Elim(identity[i:i+w]+R[i:i+w]).kernel
                windows+=1
            for j in range(w+1):
                assert len(Elim(identity[j:]+R[j:]).order)==n
                prefixes+=1
    return windows,prefixes


def anchors():
    samples=0
    rng=Random(1020)
    for n in [*range(12,25),64,96]:
        a,b=shifts(n)
        N=1<<n
        for g in sorted({1,max(1,a//3),min(b,n-2*b+1)}):
            for k1 in (1, rng.getrandbits(n)|1):
                pm=(1<<(n-g))-1
                I=pow(k1,-1,N)
                G=rng.getrandbits(n)
                bins=axes(n,k1,g)
                for _ in range(100):
                    u=rng.randrange(N)
                    v=[]
                    for t in (u,(u+G)%N):
                        first=t^(t>>a)
                        y=k1*first%N
                        pre=y^(y>>b)
                        pr=pre&pm
                        represented=(pre&~pm)|invshift(pr,b,n)
                        changed=y^represented
                        raymask=0
                        high=pre>>(n-g)
                        for sh in range(b,n,b):
                            raymask^=(high<<(n-g))>>sh
                        assert changed==raymask
                        v.append(I*represented%N)
                    delta=(v[1]-v[0]-G)%N
                    for k,s in bins:
                        x=k*delta%N
                        assert min(x,N-x)<=1<<s
                    samples+=1
    return samples


def counterexample():
    checks=0
    for n in [*range(12,25),64,128]:
        a,b=shifts(n)
        d=saddle_dimension(n)
        l=n-2*a
        s=n-a+d
        m=n-s
        if d<m or l+d>s-b or s-l<=s-b+m-1:
            continue
        k1=1+(1<<(s-l))
        # The argument in the report proves the claim for every base. Here the
        # constant middle digit ranges over every value through n=24.
        N=1<<n
        for Y in (range(1<<m) if n<=24 else [0,(1<<m)-1,0x55% (1<<m)]):
            G,base,free=instance(n,d,k1,Y<<(s-b),0)
            values=set()
            for j in range(1<<m) if n<=64 else [0,1,2,(1<<m)-1,(1<<(m-1))-1]:
                u=base|(j<<l)
                y=k1*(u^(u>>a))%N
                other=(u+G)%N
                z=k1*(other^(other>>a))%N
                assert (z-y)%N==1<<s
                values.add(((z^(z>>b))-(y^(y>>b)))%N)
            assert len(values)>=2
            checks+=1
    return checks

if __name__=='__main__':
    print('maximum windows and zero-prefix ranks',*ranks())
    print('physical inverse anchor and reciprocal bin checks',anchors())
    print('constant-difference obstruction cases',counterexample())
