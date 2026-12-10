"""Cyclic output differences and folded saddle strips using the variable-width reporter."""
from hull import Elim,band,inverse_mixer,lin,mix,shifts,translation
from adaptive import gray,pos


def range_seeds(n,k1,k2,G,left,right,target,start,length,counts,base=0,width=None):
    N = 1 << n
    width = n if width is None else width
    assert 0<=width<=n and not base % (1 << width) and 0<length<=N
    j = (length-1).bit_length()
    h = n-j
    lo = min(j,width)
    low = (1 << j)-1
    cols = left[:lo]+right[:j]
    directions = [1 << i for i in range(lo)]+[N << i for i in range(j)]
    elim = Elim(cols)
    rhs = target^lin(left,base&low)
    l,r = ([elim.reduce(x)[0] for x in side[j:]] for side in (left,right))
    qt = elim.reduce(rhs)[0]
    inv = inverse_mixer(n,k1,k2)
    slab = max(0,width-j)
    for D in sorted({((start >> j)+c) % (1 << h) for c in range(3)}):
        for x in translation(h,l,r,qt,D,0,slab,[(0,base >> (slab+j))],n-len(elim.order),counts):
            y = (x+D) % (1 << h)
            missing,code = elim.reduce(rhs^lin(left[j:],x)^lin(right[j:],y))
            assert not missing
            fixed = (base&low)|(x << j)|(y << (n+j))
            for lift in elim.lifts(code):
                pair = fixed^lin(directions,lift)
                xl,xh = pair % N,pair >> n
                counts[3] += 1
                if (xh-xl-start) % N<length:
                    u = inv(xl)
                    if mix(u+G,n,k1,k2)==xh:
                        yield u


def folded(n,k1,k2,G,base,free,p,left,right,target,counts):
    a,b = shifts(n)
    N = 1 << n
    low = (1 << p)-1
    assert k1 % (1 << p)==1
    diff = (k2-1) % N
    precision = (diff&-diff).bit_length()-1 if diff else n
    elim = Elim(left[precision:]+right[precision:])
    def project(cols):
        return [elim.reduce(lin(cols,(1 << j)^((1 << j) >> b)))[0] for j in range(n)]
    l,r = project(left),project(right)
    v0 = base^(base >> a)
    other = (base+G) % N
    v1 = other^(other >> a)
    raw = [1 << j for j in pos(free)]
    dirs = [j^(j >> a) for j in raw]
    assert all(v&~(v0^v1)==0 for v in dirs)
    assert all(not (x&y) for i,x in enumerate(dirs) for y in dirs[:i])
    D = (-1-k1*(v0+v1)) % N
    t = elim.reduce(target)[0]^lin(r,N-1)^lin(l,v0&low)^lin(r,(~v1)&low)
    d = len(raw)
    lc = [lin(l,x&low)^lin(r,x&low) for x in dirs]+l[p:]
    rc = [0]*d+r[p:]
    size = d+n-p
    for carry in (0,1):
        jump = (((D >> p)+carry) << d) % (1 << size)
        for word in translation(size,lc,rc,t,jump,0,size,[(0,0)],n-len(elim.order),counts):
            u = base^lin(raw,word % (1 << d))
            y = k1*(u^(u >> a)) % N
            if y >> p != word >> d or ((y&low)+(D&low)) >> p != carry:
                continue
            if lin(left,mix(u,n,k1,k2))^lin(right,mix(u+G,n,k1,k2))==target:
                yield u
