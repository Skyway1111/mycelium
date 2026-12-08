"""Bit-level witnesses and checks on the overlap between two first-shift digits."""
from geometry import shifts
from random import Random


def high_options(v,w,G,a,h,c,unchanged):
    """Possible right A_a digit given the low words and the left A_a digit."""
    mask=(1<<c)-1
    assert ((v^w)>>h)&mask==mask
    active_offset=a if unchanged=='bottom' else 0
    original=((G>>(active_offset+h+1))^((v^w)>>(h+1)))&mask
    middle=original if unchanged=='bottom' else original^((v>>h)&mask)
    middle_after=middle^mask if unchanged=='bottom' else middle
    top=((v>>(a+h))&mask)^middle
    advance=G>>(2*a+h)
    return {middle_after^((top+advance+carry)&mask) for carry in (0,1)}


def planted(n,h,c,phase,unchanged,rng):
    a,_=shifts(n);N=1<<n
    assert h>0 and h+c+1<=min(a,n-2*a)
    u,G=rng.randrange(N),rng.randrange(N)
    still=0 if unchanged=='bottom' else a
    active=a-still
    G&=~(((1<<(h+c+1))-1)<<still)
    if still:
        G&=~(1<<(a-1));u&=~(1<<(a-1))
    for i in range(h,h+c+1):
        bit=1<<(active+i)
        G=(G&~bit)|(((i+phase)&1)<<(active+i))
    first=active+h-1;incoming=1-((G>>(first+1))&1)
    G=(G&~(1<<first))|(incoming<<first)
    u=(u&~(1<<first))|(incoming<<first)
    for i in range(active+h,active+h+c):
        u=(u&~(1<<i))|((1-((G>>(i+1))&1))<<i)
    up=(u+G)%N;v=u^(u>>a);w=up^(up>>a)
    mask=(1<<c)-1
    assert ((u^up)>>(still+h))&((1<<(c+1))-1)==0
    assert ((w>>(a+h))&mask) in high_options(v,w,G,a,h,c,unchanged)
    return int(((u%(1<<(2*a+h)))+(G%(1<<(2*a+h))))>>(2*a+h))


def check(n,u,G,h,c):
    a,_=shifts(n);N=1<<n
    assert h+c<=n-2*a
    up=(u+G)%N
    v=u^(u>>a);w=up^(up>>a)
    x,y,z=(u>>q for q in (0,a,2*a))
    X,Y,Z=(up>>q for q in (0,a,2*a))
    mask=(1<<c)-1
    # Flip indicators are recoverable from the observed low pair when the other
    # lane is unchanged. Two successive active sites determine the raw bit.
    known=0
    for i in range(h,h+c-1):
        f=((v^w)>>i)&3
        for inactive,active,off in ((x^X,y,a),(y^Y,x,0)):
            if ((inactive>>i)&3)==0 and f&1:
                nxt=(f>>1)^((G>>(off+i+1))&1)
                assert ((active>>i)&1)==nxt
                known+=1
    low=(v^w)>>h&mask
    high=((v^w)>>(a+h))&mask
    assert low^high==((x^X^z^Z)>>h)&mask
    return known


def rigid(n,h,c,phase,rng):
    # Plant one of the two fixed middle digits in the constructive family.
    a,_=shifts(n);N=1<<n;mask=(1<<c)-1
    # Pick real seeds until the single bottom incoming carry is active.
    G=rng.randrange(N)&~(((1<<(h+c+1))-1)<<a)
    for i in range(h,h+c+1):
        G=(G&~(1<<i))|(((i+phase)&1)<<i)
    while True:
        u=rng.randrange(N)
        x_in=((u% (1<<h)+G%(1<<h))>>h) if h else 0
        if (x_in^((G>>h)&1))==1 and ((u%(1<<a)+G%(1<<a))>>a)==0:break
        if h==0 and not G&1:return 0
    fixed=rng.randrange(2)
    for i in range(h,h+c):
        u=(u&~(1<<i))|((1-((G>>(i+1))&1))<<i)
        u=(u&~(1<<(a+i)))|(fixed<<(a+i))
    # A low-limb change can affect the seam; regenerate a bridge at a-1.
    if ((u%(1<<a)+G%(1<<a))>>a):
        G&=~(1<<(a-1));u&=~(1<<(a-1))
    up=(u+G)%N;v=u^(u>>a);w=up^(up>>a)
    assert ((v^w)>>h)&((1<<(c+1))-1)==(1<<(c+1))-1
    assert ((u>>a)^(up>>a))>>h&mask==0
    for i in range(h,h+c):
        assert (v>>i)&1==(1-((G>>(i+1))&1))^fixed
    high=((w>>(a+h))-(v>>(a+h)))&mask
    top=((up>>(2*a+h))-(u>>(2*a+h)))&mask
    assert high==(-top if fixed else top)&mask
    return 1


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');args=p.parse_args()
    rng=Random(21021);total=given=0
    for n in ([64] if args.smoke else list(range(12,25))+[64,128,256]):
        a,_=shifts(n);r=n-2*a
        if r<1:continue
        for k in range(120 if args.smoke else 1500):
            u,G=rng.getrandbits(n),rng.getrandbits(n)
            h=rng.randrange(r);c=rng.randint(1,r-h)
            given+=check(n,u,G,h,c);total+=1
    forced=sum(rigid(64+(k%3)*64,0,3,1,rng) for k in range(20 if args.smoke else 2400))
    print('joint masks',total,'recovered raw bits',given,'forced high displacements',forced)
    for lane in ('bottom','middle'):
        carries=[planted(128,1+k%2,4,k%2,lane,rng) for k in range(20 if args.smoke else 2400)]
        assert set(carries)=={0,1}
        print(lane,'unchanged, two-choice digit checks',len(carries),'with incoming carry',sum(carries))
