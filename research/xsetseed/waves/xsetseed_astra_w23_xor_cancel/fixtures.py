"""Dense cyclic families with independently prescribed invertible terminal minors."""
from solve import Elim, lin
from correlated import family as residual_family, random_gl


def identity(k):
    return [1 << i for i in range(k)]


def inverse(columns):
    e = Elim(columns)
    if e.kernel:
        raise ValueError("singular matrix")
    return [e.reduce(x)[1] for x in identity(len(columns))]


def cell(U, V, rng):
    k = len(U)
    eye = identity(k)
    X, Y = random_gl(k, rng), random_gl(k, rng)
    Vinv = inverse(V)
    A = identity(2*k)
    B = [i | (x << k) for i, x in zip(eye, X)] + [i << k for i in eye]
    C = eye + [y | (i << k) for i, y in zip(eye, Y)]
    D = eye + [lin(Y, u ^ vi) | (u << k) for u, vi in zip(U, Vinv)]
    return [a | (c << (2*k)) for a, c in zip(A, C)] + [b | (d << (2*k)) for b, d in zip(B, D)]


def family(n, U, V, rng):
    even = n - n % 2
    w, g = even // 2, len(U)
    s = w - 2*g
    if s < 0 or s == 1:
        raise ValueError("residual half width must be zero or at least two")
    if s == 0:
        residual = []
    elif s == 2:
        residual = cell([1], [1], rng)
    elif s == 3:
        eye = identity(3)
        residual = [a | (c << 3) for a, c in zip(eye, [1,3,6])] + [b | (d << 3) for b, d in zip([3,6,4],eye)]
    else:
        residual = residual_family(2*s, 1, rng)
    active = cell(U, V, rng)
    R = [0] * even
    for block, width, start in ((residual,s,0), (active,2*g,s)):
        for j, col in enumerate(block):
            loc = (j % width) + start + (w if j >= width else 0)
            R[loc] = ((col % (1 << width)) << start) | ((col >> width) << (w + start))
    if n % 2:
        R = [(x % (1 << w)) | ((x >> w) << (w+1)) for x in R]
        R.insert(w, 1 << w)
    return R


def audit(n, U, V, R):
    g = len(U)
    ri = inverse(R)
    assert [c >> (n-g) for c in R[-g:]] == U
    assert [c >> (n-g) for c in ri[-g:]] == V
    windows, quadrants, prefixes = 0, 0, 0
    if n % 2 == 0:
        w = n//2
        for row in (0,w):
            for col in (0,w):
                assert len(Elim([(x >> row) % (1 << w) for x in R[col:col+w]]).order) == w
                quadrants += 1
        for start in range(n):
            ids = [(start+i) % n for i in range(w)]
            assert len(Elim([1 << j for j in ids] + [R[j] for j in ids]).order) == n
            windows += 1
        for p in range(1,w+1):
            assert len(Elim(identity(n)[p:] + R[p:]).order) == n
            prefixes += 1
    # Rank g of each terminal minor implies full row rank on every row subset.
    assert not Elim(U).kernel and not Elim(V).kernel
    return windows, quadrants, prefixes, 2


def rows(left,right,target):
    n = len(left)
    return [[sum((c >> j & 1) << i for i, c in enumerate(cols)) for cols in (left,right)]
            + [target >> j & 1] for j in range(n)]


def variants(g):
    eye = identity(g)
    perm = eye.copy()
    if g >= 2:
        perm[0], perm[1] = perm[1], perm[0]
    shift = [1 << ((i+1) % g) for i in range(g)]
    d = min(g,max(2,round(5*g/12)))
    partial = [1 << ((i+1) % d) if i < d else 1 << i for i in range(g)]
    # Independent rank-one transvections, including dense row vectors.
    U = [x ^ (1 if i % 2 else 0) for i,x in enumerate(eye)]
    V = [x ^ ((1 << (g-1)) if i < g-1 else 0) for i,x in enumerate(eye)]
    # I + vv^t, with even support, is symmetric, orthogonal and involutory.
    v = (1 << (g & ~1)) - 1
    orth = [x ^ (v if x & v else 0) for x in eye]
    return dict(identity=(eye,eye), transposition=(perm,perm), shift=(shift,inverse(shift)),
                partial=(partial,inverse(partial)),
                triangular=(U,V), orthogonal=(orth,orth))


def extremal_family(n, rng):
    """Attain floor(n/3) identity sites for even n >= 4, with all cyclic half cuts."""
    w = n//2
    blocks, rem = divmod(w,3)
    if rem == 1:
        blocks -= 1
        rem = 4
    small = [(cell([1],[1],rng),2,1) for _ in range(rem//2)]
    if blocks:
        k = blocks
        I = identity(3)
        base = [a | (c << 3) for a,c in zip(I,(5,6,4))] + [b | (d << 3) for b,d in zip((1,2,7),(2,3,4))]
        def lower():
            return [x | (rng.getrandbits(k) & -(2*x)) for x in identity(k)]
        L = [lower() for _ in range(6)]
        S = [lower() if j < 4 else inverse(L[j]) for j in range(6)]
        big = [sum(lin(L[i],z) << (i*k) for i in range(6) if col >> i & 1)
               for j,col in enumerate(base) for z in S[j]]
        small.append((big,3*k,2*k))
    g = sum(h for _,_,h in small)
    R = [0] * (2*w)
    off0,off1 = 0,w-g
    for mat,size,h in small:
        local = list(range(off0,off0+size-h)) + list(range(off1,off1+h))
        off0 += size-h
        off1 += h
        inds = local + [w+x for x in local]
        embedding = [1 << i for i in inds]
        for i,col in zip(inds,mat):
            R[i] = lin(embedding,col)
    if n%2:
        R = [(x % (1 << w)) | ((x >> w) << (w+1)) for x in R]
        R.insert(w,1 << w)
    return g,R
