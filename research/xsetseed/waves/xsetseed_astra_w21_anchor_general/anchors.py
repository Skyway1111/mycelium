"""Full-word anchor join on an arbitrary pair of coordinate projections."""
from collections import defaultdict
from itertools import product
from prior import Elim, gray, invshift, inverse_mixer, lin, mix, shifts, lll


def runs(mask):
    while mask:
        lo = (mask & -mask).bit_length() - 1
        first_zero = (~(mask >> lo)) & ((mask >> lo) + 1)
        hi = lo + first_zero.bit_length() - 1
        yield lo, hi
        mask ^= (1 << hi) - (1 << lo)


def frequencies(n, axes):
    N = 1 << n
    scales = [r for _, r in axes]
    rows = [[v*r for v, r in axes]]
    for i in range(1,len(axes)):
        row = [0]*len(axes)
        row[i] = N*scales[i]
        rows.append(row)
    out = []
    for row in lll(rows):
        size = sum(map(abs,row))
        if row[0] and 4*size < N:
            out.append((row[0]//scales[0], (size-1).bit_length()))
    return out


def decompose(dirs, first, second):
    """Split a binary fiber into invisible lifts, two private charts and their cosets."""
    seen = first | second
    proj = Elim([v & seen for v in dirs])
    lifts = [lin(dirs,c) for c in proj.kernel]
    visible = [lin(dirs,c) for _,c in proj.pivots.values()]
    def private(other):
        return [lin(visible,c) for c in Elim([v & other for v in visible]).kernel]
    a,b = private(second),private(first)
    basis = a+b
    e = Elim(basis)
    common = []
    for v in visible:
        if e.reduce(v)[0]:
            common.append(v)
            basis.append(v)
            e = Elim(basis)
    return a,b,common,lifts


def reporter(n,k1,k2,G,left,right,target,pl,pr,first,second,counts,section=None,tagbits=0):
    N = 1 << n
    mask = N-1
    a,b = shifts(n)
    assert not first & second and 0 < pl <= n and 0 < pr <= n
    assert first & ((1<<pl)-1) == (1<<pl)-1
    assert (second >> n) & ((1<<pr)-1) == (1<<pr)-1
    assert (first|second) >> (2*n) == 0
    row = Elim(left+right)
    missing,origin = row.reduce(target)
    if missing:
        return
    dirs = row.kernel
    if section is not None:
        # Physical section specified by left-output bit values.
        fixed,values = section
        sect = Elim([v&fixed for v in dirs])
        missing,offset = sect.reduce((origin^values)&fixed)
        if missing:
            return
        origin ^= lin(dirs,offset)
        dirs = [lin(dirs,c) for c in sect.kernel]
    dA,dB,common,lifts = decompose(dirs,first,second)
    I,J = pow(k1,-1,N),pow(k2,-1,N)
    p = min(pl,pr)
    holes = ((((first|second) & mask) ^ mask) | (((first|second) >> n) ^ mask))
    axes = [(1,2*((1<<(n-a))-1))]
    for shift in range(b,n,b):
        lo,hi = max(0,p-shift),n-shift
        if lo < hi:
            axes.append(((I<<lo)%N,2*((1<<(hi-lo))-1)))
    for lo,hi in runs(holes):
        axes.append(((I*J<<lo)%N,2*((1<<(hi-lo))-1)))
    freq = frequencies(n,axes)
    def addr(x):
        return tuple(((k*x)&mask)>>s for k,s in freq)
    def neighbors(key):
        return product(*[tuple({(value+j) % (1<<(n-s)) for j in (-1,0,1)})
                         for value,(_,s) in zip(key,freq)])
    def key(word,own,p,side):
        parts = word & own
        x,y = parts & mask, parts >> n
        prefix = J*(x if side==0 else y) % (1<<p)
        corr = invshift(prefix,b,n)-prefix
        return I*(J*((x-y) if side==0 else (y-x))+corr)
    e = tagbits
    assert e >= 0 and (e == 0 or e <= min(pl,pr)-2*b)
    assert e <= min(a,n-a)
    options = stride_tags(e,a,G)
    def tag(word,p):
        if not e:
            return 0
        return I*invshift(J*word % (1<<p),b,n) % (1<<e)
    invert = inverse_mixer(n,k1,k2)
    for _,fixed in gray(common):
        base = origin ^ fixed
        table = defaultdict(list)
        present = set()
        for _,v in gray(dB):
            t = tag((base^v)>>n,pr)
            table[t,addr(key(base^v,second,pr,1))].append(v)
            present.add(t)
            counts[0] += 1
        for _,u in gray(dA):
            counts[1] += 1
            probe = addr(key(base^u,first,pl,0)+G)
            eligible = options[tag(base^u,pl)]
            tags = [t for t in (eligible if len(eligible)<len(present) else present) if t in eligible and t in present]
            for t,bucket in product(tags,neighbors(probe)):
                for v in table.get((t,bucket),()):
                    pair0 = base^u^v
                    for _,lift in gray(lifts):
                        pair = pair0 ^ lift
                        counts[2] += 1
                        seed = invert(pair&mask)
                        if mix(seed+G,n,k1,k2) == pair>>n:
                            yield seed


def quadrant_matrix(n,rng):
    """Four nonsingular quadrants, every ordinary half window nonsingular."""
    w = n//2
    assert 2*w == n and w >= 4
    # Order-three pairs across the two ends. A possible three-dimensional
    # middle uses multiplication by X modulo X^3+X+1.
    pairs = w//2 if w%2==0 else (w-3)//2
    V = [0]*w
    for i in range(pairs):
        j = w-1-i
        V[i],V[j] = (1<<i)|(1<<j),1<<i
    if w%2:
        V[pairs:pairs+3] = [2<<pairs,4<<pairs,3<<pairs]
    def triangle(up,split=None):
        cols=[]
        for i in range(w):
            allowed = ((1<<i)-1) if up else ((1<<w)-(2<<i))
            if split is not None:
                allowed &= ((1<<split)-1) if i<split else ((1<<w)-(1<<split))
            cols.append((1<<i)|(rng.getrandbits(w)&allowed))
        return cols
    L0,T0 = triangle(False),triangle(False)
    split = w-pairs
    L1,T1 = triangle(True,split),triangle(True,split)
    return ([lin(L0,x)|(lin(L1,x)<<w) for x in T0] +
            [lin(L0,x)|(lin(L1,lin(V,x))<<w) for x in T1])


def stride_tags(e,a,G):
    """Possible right low first-shift words indexed by the left word."""
    Q = 1<<e
    rel = [set() for _ in range(Q)]
    for u in range(Q):
        x = (u+G) % Q
        for v in range(Q):
            for carry in (0,1):
                y = (v+(G>>a)+carry) % Q
                rel[u^v].add(x^y)
    return rel
