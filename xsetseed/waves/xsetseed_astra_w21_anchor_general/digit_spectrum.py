"""Average affine-cover transfer for a uniformly enumerated digit of a physical difference."""
from functools import cache
from prior import lin
from hull import digit_hull

SCALE = 1 << 48
# The polynomial is increasing above 1. Round its root upward on a dyadic grid.
low,high=SCALE,2*SCALE
while high-low>1:
    mid=(high+low)//2
    if mid**5 <= mid**3*SCALE**2+SCALE**5:
        low=mid
    else:
        high=mid
ROOT_UP=high


def ceildiv(x,y):
    return -(-x//y)


@cache
def cover(bits,d,ci,co):
    q=1<<bits
    t=d+ci if co else q-d-ci
    if not t:
        return 0,0
    dim=2*(t.bit_length()-1)-((t&-t).bit_length()-1)
    cost=ceildiv(ROOT_UP**dim*SCALE,SCALE**dim)
    split=0
    for k in range(1,bits):
        total=0
        for c in (0,1):
            l=cover(k,d% (1<<k),ci,c)[0]
            r=cover(bits-k,d>>k,c,co)[0]
            total+=l*r
        trial=ceildiv(total,SCALE)
        if trial<cost:
            cost,split=trial,k
    return cost,split


def pieces(n,at,bits,D,ci,co):
    """Disjoint physical carry cells, returned through their affine supersets."""
    d=(D>>at)% (1<<bits)
    cost,k=cover(bits,d,ci,co)
    if not cost:
        return
    if not k:
        base,dirs=digit_hull(bits,d,ci,co)
        def embed(pair):
            x=pair% (1<<bits)
            y=pair>>bits
            return (x|(y<<n))<<at
        yield embed(base),list(map(embed,dirs)),[(at+bits,co)]
        return
    for c in (0,1):
        for v,U,trace in pieces(n,at,k,D,ci,c):
            for w,V,more in pieces(n,at+k,bits-k,D,c,co):
                yield v^w,U+V,trace+more


def digit_cells(n,lo,k,D,limit=12):
    if not k:
        yield 0,[],[],0,0
        return
    def extend(at,base,dirs,trace,first,c):
        if at==lo+k:
            yield base,dirs,trace,first,c
            return
        width=min(limit,lo+k-at)
        for co in (0,1):
            for x,U,more in pieces(n,at,width,D,c,co):
                yield from extend(at+width,base^x,dirs+U,trace+more,first,co)
    for c in (0,1):
        yield from extend(lo,0,[],[(lo,c)],c,c)


def translated(n,left,right,target,D,r,lowword,lo,k,cnt,limit=12):
    from common import translation
    mask=(1<<n)-1
    assert r<=lo and lo+k<=n and D % (1<<r)==0
    if k==0:
        yield from translation(n,left,right,target,D,r,n-r,[(lowword,0)],n,cnt)
        return
    kept=list(range(r,lo))+list(range(lo+k,n))
    lowbits=lo-r
    lowpart=(D>>r)% (1<<lowbits)
    want=target^lin(left,lowword)^lin(right,lowword)
    for origin,dirs,trace,ci,co in digit_cells(n,lo,k,D,limit):
        # Each affine digit parameter is an inactive shared coordinate.
        h=len(dirs)
        ls=[lin(left,u&mask)^lin(right,u>>n) for u in dirs]+[left[i] for i in kept]
        rs=[0]*h+[right[i] for i in kept]
        width=len(ls)
        step=((lowpart+(((D>>(lo+k))+co-ci)<<lowbits))<<h)% (1<<width)
        t=want^lin(left,origin&mask)^lin(right,origin>>n)
        for z in translation(width,ls,rs,t,step,0,width,[(0,0)],n,cnt):
            v=z>>h
            x=lowword|((v% (1<<lowbits))<<r)|((v>>lowbits)<<(lo+k))
            pair=origin^lin(dirs,z% (1<<h))
            x|=pair&mask
            y=(x+D)&mask
            if (y>>lo)% (1<<k)!=(pair>>(n+lo)) % (1<<k):
                continue
            if all((((x% (1<<at))+(D% (1<<at)))>>at)==c for at,c in trace):
                yield x


def certificate(B=12):
    totals=[sum(cover(B,d,c,o)[0] for d in range(1<<B) for o in (0,1)) for c in (0,1)]
    assert totals[0]==totals[1]
    # Compare average row sum to 2^(-0.069 B) v0^(2B), using a lower root.
    num,den=totals[0],(1<<B)*SCALE
    assert (num*SCALE**(2*B))**1000 * (1<<(69*B)) <= (den*low**(2*B))**1000
    return totals[0],den
