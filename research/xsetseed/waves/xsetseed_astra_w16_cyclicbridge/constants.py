"""Exact exponent arithmetic, matrix ranks, and finite phase-mask inclusions."""
from fractions import Fraction as F
from math import log2
from random import Random

def phase_check():
    rng=Random(161616)
    checked=0
    for n,p,z in ((64,31,3),(257,71,2),(4096,431,7),(65536,2003,11)):
        a,b=(30*n+32)//64,(27*n+32)//64
        places=rng.sample(range(1,n),5)
        def centered(i): return (z*i+p//2)%p-p//2
        e=[centered(x) for x in places]+[0]
        l=min(e);u=max(e);w=max(2,p//7)
        narrow={i for i in range(n) if z*i%p<w}
        wide={i for i in range(n) if (z*i-l)%p<min(p,w+u-l)}
        for j in places+[0]:
            assert all(i+j in wide for i in narrow if i+j<n)
        checked+=len(narrow)*(len(places)+1)
        shifted={x-b for x in narrow if x>=b}
        assert all(((i+b)<n and (i+b) in narrow) == (i in shifted) for i in range(min(n,20)))
    return checked

def ranks(t):
    assert t%2==0
    n=64*t;s=15*t;r=17*t//2
    ext=[i for i in range(n) if not s<=i<s+r]
    pi=list(range(s+r-1,s-1,-1))+ext[::-1]
    assert len(set(pi))==n and not set(pi[:s])&set(range(s))
    assert not set(pi[-27*t:])&set(range(n-27*t,n))
    assert set(pi[:r])==set(range(s,s+r))
    return n

def top_only(n):
    b=(27*n+32)//64;h=n-2*b
    d=max(1,(15*n+64)//128);p=h-d
    m=1<<(n-d);U=1<<d
    J=17*(1+(1<<b));K=pow(J,-1,1<<n);seen=set()
    for lo in range(U):
        for hi in range(U):
            w=((lo^hi)<<p)|(hi<<(p+b))
            other=w|((U-1)<<(p+2*b))
            assert ((K*w)^(K*other))%(1<<(n-d))==0
            def undo(z):return z^(z>>b)^(z>>(2*b))
            seen.add((undo(other)-undo(w))%m)
    assert len(seen)==U*U
    return len(seen)

def stride_tables():
    for d in range(2,9):
        m=(1<<d)-1
        high=sum(1<<j for j in range(0,d,2))
        tags={(u^v,((u+1)^(v+high))&m) for u in range(m+1) for v in range(m+1)}
        assert len(tags)>=8**(d//2-1)
    return 7

def main():
    k=F(1,3);theta=F(2,3)
    assert 1-k+theta*k/2==1-theta*(1-2*k)==F(7,9)
    first=(F(113,128)-F(7,9))*F(3,16)
    print('s/log2(n) sufficient ceilings',*(1/log2(1/float(x)) for x in (first,F(15,256),F(15,128))))
    for d in (F(0),F(7,10),F(15,2)):
        l=(F(15,2)-d)/2; g=F(143,10)
        j=max(0,10-d+l+g-27)
        assert 34+2*l+g+2*d+j>=F(113,2)
    assert 34+2*F(17,5)+F(143,10)+2*F(7,10)==F(113,2)
    assert all(ranks(t)==64*t for t in (2,10,64))
    r=F(17,2);c=15+r;v=2*r
    assert v+15+c==64-v+r==64-r==F(111,2)
    assert 28+8+2*8==64-12==52
    for D in (7,9,11,12):
        u=min(10,F(27-D,2))
        assert max(20-u,u+D-7)==max(10,F(13+D,2))
    print('finite phase inclusions',phase_check())
    print('radix-four stride tables',stride_tables())
    print('top-only physical differences',sum(top_only(n) for n in [*range(12,25),64]))

if __name__=='__main__': main()
