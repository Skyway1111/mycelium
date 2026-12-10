"""Cancel equal high digits on each target coset and separate its other bits."""
from itertools import product
from collections import defaultdict
from shared import Elim, band, decompose, frequencies, gray, inverse_mixer, lin, mix, shifts
from prior import invshift


def random_gl(n, rng):
    cols = []
    while len(cols) < n:
        x = rng.getrandbits(n)
        if Elim(cols).reduce(x)[0]:
            cols.append(x)
    return cols


def family(n, g, rng):
    """Four dense invertible quadrants with all ordinary and cyclic half windows full."""
    w = n // 2
    k = w // 2
    assert n == 2*w and w >= 4 and 0 < g <= k
    # Use one size-three cell if w is odd; it occupies lower, unselected indices.
    t = 3 if w % 2 else 0
    k = (w-t)//2
    assert g <= k
    P, Q = random_gl(k, rng), random_gl(k, rng)
    B, C = [1 << i for i in range(w)], [1 << i for i in range(w)]
    for i in range(k):
        B[t+i] ^= P[i] << (t+k)
        C[t+k+i] ^= Q[i] << t
    if t:
        # Lower and upper unipotents; I+CB must be invertible.
        B[:3], C[:3] = [3,6,4], [1,3,6]
    def lower(i, stop):
        return (1 << i) | ((rng.getrandbits(stop) >> (i+1)) << (i+1))
    L = [lower(i,w) for i in range(w)]
    T = [lower(i,w-g) if i<w-g else 1<<i for i in range(w)]
    return ([L[i] | (C[i]<<w) for i in range(w)] +
            [lin(L,lin(B,v)) | (v<<w) for v in T])


def freeze(dirs, mask):
    e = Elim([v & mask for v in dirs])
    fixed = [lin(dirs,c) for _,c in e.pivots.values()]
    free = [lin(dirs,c) for c in e.kernel]
    return fixed,free


def report(n,k1,k2,G,left,right,target,g,h,counts,section=None):
    a,b = shifts(n)
    N = 1<<n
    mask = N-1
    p = n-g
    prefix = (1<<p)-1
    moved = band(p,n-h)
    eq = Elim(left+right)
    missing,origin = eq.reduce(target)
    if missing:
        return
    dirs = eq.kernel
    if section is not None:
        fixed,values = section
        sl = Elim([v&fixed for v in dirs])
        missing,offset = sl.reduce((origin^values)&fixed)
        if missing:
            return
        origin ^= lin(dirs,offset)
        dirs = [lin(dirs,c) for c in sl.kernel]
    A,B,C,lifts = decompose(dirs,prefix,prefix<<n)
    assert all(not ((v^(v>>n))&moved) for v in A+B+lifts)
    I,J = pow(k1,-1,N),pow(k2,-1,N)
    axes = [(1,2*((1<<(n-a))-1))]
    for shift in range(b,n,b):
        lo,hi = max(0,p-shift),n-shift
        if lo<hi:
            axes.append(((I<<lo)%N,2*((1<<(hi-lo))-1)))
    if h:
        axes.append(((I*J<<(n-h))%N,2*((1<<h)-1)))
    freq = frequencies(n,axes)
    def addr(x):
        return tuple((f*x&mask)>>s for f,s in freq)
    def neighbors(x):
        return product(*(tuple({(t+j)%(1<<(n-s)) for j in (-1,0,1)})
                         for t,(_,s) in zip(addr(x),freq)))
    def anchor(z):
        low = J*z & prefix
        return I*(J*(z&prefix)+invshift(low,b,n)-low)
    invert = inverse_mixer(n,k1,k2)
    for _,common in gray(C):
        base = origin^common
        mismatch = (base^(base>>n))&moved
        positions = list(bits(mismatch))
        on_a = sum(1<<s for s in positions[::2])
        on_b = mismatch^on_a
        # On A-owned sites freeze the B variations, and conversely.
        fa,aa = freeze(A,on_b)
        fb,bb = freeze(B,on_a)
        for _,fixed_a in gray(fa):
            for _,fixed_b in gray(fb):
                root = base^fixed_a^fixed_b
                rows = defaultdict(list)
                for _,v in gray(bb):
                    z = root^v
                    difference = 2*(z&on_b)-on_b
                    rows[addr(anchor(z>>n)-I*J*difference)].append(v)
                    counts[0] += 1
                for _,u in gray(aa):
                    z = root^u
                    difference = 2*(z&on_a)-on_a
                    for key in neighbors(anchor(z)+G+I*J*difference):
                        for v in rows.get(key,()):
                            for _,lift in gray(lifts):
                                pair = z^v^lift
                                seed = invert(pair&mask)
                                counts[2] += 1
                                if mix(seed+G,n,k1,k2)==pair>>n:
                                    yield seed
                    counts[1] += 1


def bits(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length()-1
        mask ^= bit
