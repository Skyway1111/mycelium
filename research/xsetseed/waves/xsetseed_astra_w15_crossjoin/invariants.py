"""Exact cut optimization, mixed-row ranks, and periodic-interface checks."""
from fractions import Fraction as F
from itertools import product
from math import gcd, log2
from random import Random

def family(n):
    assert n%64==0
    u=n//64
    middle=list(range(8*u,16*u))
    outside=[i for i in range(n) if i not in middle]
    p=list(range(n))
    for group in [middle,outside]:
        for i,j in zip(group,reversed(group)): p[i]=j
    return p

def certificate(n):
    p=family(n); s=n//64
    old=n
    for i,j in product(range(27*s+1),repeat=2):
        r=sum(k<j and z<i for k,z in enumerate(p))
        z=sum(k>=n-j and v>=n-i for k,v in enumerate(p))
        assert z==0 and r<=8*s
        for c in range(30*s+1):
            m=2*c+min(c,4*s)
            E=max(0,i-c)+max(0,j-c)
            old=min(old,max(m,n-m,i+j-r,m+i+j+E-r,n-r))
    assert old>F(113*n,128)
    return old

def scaled(g):
    if 3*g<=38:
        l=(30-g)/4; d=F(0)
    else:
        l=(81-4*g)/7; d=(-38+3*g)/7
    j=max(0,l+g-17-d); k=2*l+d
    assert 30-(2*l+g+2*d+j)==k
    return 64-k,l,d

def boundary():
    rng=Random(24015); audits=0
    for n in [256,1024,4096,16384]:
        p=n//6-1; b=(27*n+32)//64
        taps=[0,*rng.sample(range(1,n),int(log2(n))//2)]
        for z in range(1,min(31,p)):
            length=2*p//9
            block=[(z*i)%p<length for i in range(n)]
            period=p//gcd(p,z)
            assert abs(sum(block)-n*length/p)<=n/period+period
            runs=sum(v and (not i or not block[i-1]) for i,v in enumerate(block))
            assert runs<=2*(n*z//p+2)
            eta=max(min(h*z%p,-h*z%p) for h in taps)
            for i,v in enumerate(block):
                if v and any(i+h<n and not block[i+h] for h in taps):
                    phase=z*i%p
                    assert phase<=eta or phase>=length-eta
            audits+=1
    return audits

def packing():
    from certify import Packed
    rng=Random(3615); pairs=0
    for j in range(1,8):
        for n in (7,9,11):
            m=1<<n; step=1<<(n-5); q=m//step
            rays=[(rng.randrange(m),rng.randrange(1,4)) for _ in range(j)]
            idx=Packed(m,step,step-1,rays)
            def footprint(t):
                vals={0}
                for c,r in rays:
                    nxt={c*i%m for i in range(-t*r,t*r+1)}
                    vals={(a+b)%m for a in vals for b in nxt}
                # ceil((step-1)/step)+2 = 3
                return {a for a in range(q) if any(min((a*step-v)%m,(v-a*step)%m)<=3*t*step for v in vals)}
            d1=footprint(1);d9=footprint(9)
            for a,b in product(range(q),repeat=2):
                seen=idx.owner[b] in idx.neighbors[idx.owner[a]]
                if (b-a)%q in d1: assert seen
                if seen: assert (b-a)%q in d9
                pairs+=1
    return pairs

if __name__=='__main__':
    counts=[len({(u^v,((u+g+c)&7)^((v+h+d)&7))
                 for u,v,c,d in product(range(8),range(8),range(2),range(2))})
            for g,h in product(range(8),repeat=2)]
    assert max(counts)==50
    print('three-bit stride pairs',len(counts),'maximum',max(counts))
    for n in (64,128):
        print('n',n,'old prefix minimum',certificate(n),'new',56*n//64)
    for g in map(F,[0,8,12,F(38,3),14,F(143,10)]):
        print('g, time, limb, top',g,*scaled(g))
    assert scaled(F(143,10))[0]==F(113,2)
    print('periodic masks',boundary(),'packed address pairs',packing())
