"""Physical one-bit witnesses on unequal, gapped raw masks, in either limb."""
from itertools import product

def mask(n):return (1<<n)-1
def subsets(S):
    z=0
    while True:
        yield z
        z=(z-S)&S
        if z==0:break
def run(n,side,late):
    b=(27*n+32)//64;h=n-2*b
    g=max(4,(143*n+639)//640)
    delta=min(1,h);p=h-delta;B=1<<b;P=1<<n;m=1<<(n-delta)
    R=(1<<(g-1))+3;J=R*(1+B);K=pow(J,-1,P)
    room=b-g
    if room>=5:
        e=room-5 if late else 0;positions=[e,e+2,e+4]
    elif room>=3:
        e=room-3 if late else 0;positions=[e,e+2]
    else:
        e=max(0,room-1) if late else 0;positions=[e]
    d=len(positions);L=g+d;j=max(0,p+e+L-b)
    active=sum(1<<j for j in positions)
    other=(1<<(b-g-1)) if late and b>g and side==1 else 0
    # When the upper digit is active, its companion can instead be empty.
    s0,s1=(active,other) if side==0 else (other,active)
    S=(s0<<p)|(s1<<(p+b))|(mask(delta)<<(p+2*b))
    cut0=g+s0.bit_length();cut1=g+max(s0.bit_length(),s1.bit_length())
    c=(mask(L)-R)//2
    assert c>=0 and c%2==0 and e+L<=b and p+e<b
    def lift(w):return (w^(w>>b)^(w>>(2*b)))%m
    first=set();second=set();raw_checks=0
    def within(w,wp):
        nonlocal raw_checks
        x=w*K%P;xp=wp*K%P
        assert ((x^xp)&~S)==0
        for shift,cut in ((p,cut0),(p+b,cut1)):
            assert (((w^wp)>>shift)&mask(b))>>cut==0
        first.add((lift(wp)-lift(w))%m);raw_checks+=1
    if side==0:
        representatives={}
        for x in range(1<<(p+e)):
            v=J*x
            if (v>>(p+e))&1:continue
            representatives.setdefault(v&mask(j),v&mask(p+e))
        assert 4*len(representatives)>=1<<j
        sample=list(representatives.values())
        for bottom in (sample[::max(1,len(sample)//4)] if n==64 else sample):
            for z in range(0,1<<L,113 if n==64 else 1):
                if z&R:continue
                w=bottom|(c<<(p+e))|(z<<(p+b+e))
                within(w,w+(R<<(p+e))+(R<<(p+b+e)))
    else:
        for t in range(0,1<<j,max(1,(1<<j)//4) if n==64 else 1):
            count=0
            for u in range(0,B,1721 if n==64 else 1):
                w=t|(u<<p)|(c<<(p+b+e))
                if (w*K>>(p+b+e))&1:continue
                within(w,w+(R<<(p+b+e)));count+=1
            if n<64:assert 4*count>=B
    high=set()
    for z,top in product(subsets(active),range(1<<delta)):
        rw=R*z
        w=((rw<<p) if side==0 else 0)|(rw<<(p+b))|(top<<(p+2*b))
        assert not (w*K%P)&~S
        y=lift(w);second.add(y);high.add(y>>(p+b))
    assert len(high)==1<<(d+delta)
    if n<64:
        assert len(first)*128>=1<<(L+j)
        combine={(v+w)%m for v in first for w in second}
        assert len(combine)*4>=len(first)*len(second)
        total=len(combine)
    else:
        # Bound native peak memory by grouping provably disjoint upper-digit windows.
        step=1<<delta;seen=set();total=0
        for z in subsets(active):
            small=[w for w in second if (w>>(p+b+delta))==(R*z>>delta)]
            assert len(small)==step
            combine={(v+w)%m for v in first for w in small}
            bins={v>>(p+b) for v in combine}
            assert not bins&seen
            seen.update(bins);total+=len(combine)
        assert total*4>=len(first)*len(second)
    return n,side,late,g,d,e,j,raw_checks,len(first),len(second),total

if __name__=='__main__':
    print('n,upper_active,late,height,d,first_active,clipped,physical_pairs,first_differences,second_differences,distinct_sums',flush=True)
    for n in [*range(12,25),64]:
        for side,late in product((0,1),repeat=2):print(*run(n,side,late),sep=',',flush=True)
