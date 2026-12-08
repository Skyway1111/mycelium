"""Trace the six addition windows back to the two raw second products."""
from functools import lru_cache
from random import Random

def projected_offsets():
    @lru_cache(None)
    def wires(side,step,at):
        at%=64
        if not step:return {(side,at),(side,(at+31)%64)}
        if side=='y':return wires('x',step-1,at-28)|wires('y',step-1,at-28)
        return (wires('x',step-1,at-49)|wires('x',step-1,at)|wires('y',step-1,at)|
                wires('x',step-1,at-21)|wires('y',step-1,at-21))
    return set.union(*(wires(side,i,at) for i in (0,2) for side,at in [('x',15),('y',15),('x',32)]))

def verify(n):
    a=lambda x:(x*n+32)//64
    m=(1<<n)-1;hf=n//2;r=a(17)
    def rot(x,s):return ((x<<s)|(x>>(n-s)))&m
    def step(l,h):t=l^h;return rot(l,a(49))^t^((t<<a(21))&m),rot(t,a(28))
    @lru_cache(None)
    def taps(i,side,j):
        if not i:
            return frozenset([(side,j)]+([(side,j+a(31))] if j+a(31)<n else []))
        def both(j):return taps(i-1,0,j)^taps(i-1,1,j)
        if side:return both((j-a(28))%n)
        return taps(i-1,0,(j-a(49))%n)^both(j)^(both(j-a(21)) if j>=a(21) else frozenset())
    rng=Random(31337+n)
    cap=min(hf-4,17);widths=[min(3,cap),cap]
    for case in range(2048):
        w=widths[case%2];win=(1<<w)-1
        base=[rng.getrandbits(n) for _ in (0,1)];f=[rng.getrandbits(n) for _ in (0,1)]
        z=[(c+d)&m for c,d in zip(base,f)]
        l,h=(u^(u>>a(31)) for u in z)
        outputs=[];parts=[]
        # Each source bit is itself a one-bit instance of the carry-window formula.
        src=[[] for _ in (0,1)]
        for side in (0,1):
            for j in range(n):
                carry=((base[side]&((1<<j)-1))+(f[side]&((1<<j)-1)))>>j
                src[side].append(((base[side]>>j)+(f[side]>>j)+carry)&1)
        for i in range(4):
            out=((rot((l+h)&m,r)+l)&m)>>hf;outputs.append(out)
            if i%2==0:
                pieces=[]
                for side,start in [(0,hf-r),(1,hf-r),(0,hf)]:
                    value=0
                    for k in range(w):
                        b=0
                        for a0,j in taps(i,side,start+k):b^=src[a0][j]
                        value|=b<<k
                    assert value==((h if side else l)>>start)&win
                    pieces.append(value)
                approx=sum(pieces);assert ((out-approx)&win)<=2
                parts.append(approx)
            l,h=step(l,h)
        odd=lambda hi,lo:((hi<<hf)+lo-((lo>>(hf-1))<<hf))|1
        high=(5*odd(*outputs[:2])+7*odd(*outputs[2:]))>>hf
        assert any(((high-5*parts[0]-7*parts[1]-e)&win)==0 for e in range(-6,30))
    print(f"n={n} sampled projection/Java bands 2048/2048")
if __name__=='__main__':
    for side in ('x','y'):
        print(side,sorted(k for s,k in projected_offsets() if s==side))
    for n in (16,20,24,28,32,64):verify(n)
