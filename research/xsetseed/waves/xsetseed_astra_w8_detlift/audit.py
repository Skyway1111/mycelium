"""Exact width certificates for the deterministic word lifts and disjointness tile."""
from fractions import Fraction
from functools import cache
from itertools import permutations
from math import comb, isqrt

SCALE = 1 << 160


def root_bounds(lo, hi):
    return isqrt(max(0, lo) * SCALE), isqrt(max(0, hi) * SCALE) + 1


@cache
def cosine(order, exponent):
    """Enclose cos(2 pi exponent/order) in fixed-point arithmetic."""
    exponent %= order
    if exponent == 0:
        return SCALE, SCALE
    if 2 * exponent == order:
        return -SCALE, -SCALE
    if 4 * exponent in (order, 3 * order):
        return 0, 0
    lo, hi = cosine(order // 2, exponent % (order // 2))
    lo, hi = root_bounds((SCALE + lo) // 2, (SCALE + hi + 1) // 2)
    return (-hi, -lo) if order < 4 * exponent < 3 * order else (lo, hi)


def spectrum(h, odd):
    weights = [(SCALE, SCALE)]
    for t in range(2, h + 1):
        lo, hi = cosine(1 << t, odd % (1 << t))
        probs = [((SCALE + lo) // 2, (SCALE + hi + 1) // 2),
                 ((SCALE - hi) // 2, (SCALE - lo + 1) // 2)]
        weights = [(a * c // SCALE, (b * d + SCALE - 1) // SCALE)
                   for a, b in weights for c, d in probs]
    roots = [root_bounds(a, b) for a, b in weights]
    low = high = 0
    for rank, (a, b) in enumerate(zip(
            sorted((a for a, _ in weights), reverse=True),
            sorted((b for _, b in weights), reverse=True)), 1):
        prev_hi = high
        low += a
        high += b
        if 10 * low >= 9 * SCALE:
            assert 10 * prev_hi < 9 * SCALE
            break
    return sum(x for x, _ in roots), sum(y for _, y in roots), rank


def fwht(values, modulus):
    values = values[:]
    step = 1
    while step < len(values):
        for pos in range(0, len(values), 2 * step):
            for j in range(pos, pos + step):
                a, b = values[j], values[j + step]
                values[j], values[j + step] = (a+b) % modulus, (a-b) % modulus
        step *= 2
    return values


def rank_bits(rows):
    pivots = {}
    for v in rows:
        while v:
            idx = v.bit_length()
            if idx not in pivots:
                pivots[idx] = v
                break
            v ^= pivots[idx]
    return len(pivots)


def lift_table():
    print('h char_rank F2_msb ring_width one_load two_load max_l1 odd R90')
    for h in range(1, 9):
        n = 1 << h
        primitive = pow(3, 256 // n, 257)
        assert pow(primitive, n // 2, 257) == 256
        for r in range(n):
            spectrum_mod = fwht([pow(primitive, r*x, 257) for x in range(n)], 257)
            rank = sum(z != 0 for z in spectrum_mod)
            assert rank == (n // (2 * (r & -r)) if r else 1)
        for odd in range(1, n, 2):
            rows = [sum((((a + odd*p) % n) >> (h-1)) << p
                        for p in range(n)) for a in range(n)]
            assert rank_bits(rows) == n//2 + 1
        for b in range(n):
            for p in range(n):
                extra = sum(((b & 1) - ((b >> j) & 1)) * (2 << j)
                            for j in range(1, h-1) if p & (1 << j))
                assert (b + (1 - 2*(b & 1))*p + extra - (b ^ p)) % n == 0
        data = [(spectrum(h, r), r) for r in range(1, n, 2)]
        lo = max(v[0] for v, _ in data)
        hi = max(v[1] for v, _ in data)
        scale6 = 10**6
        rounded = (lo * scale6 + SCALE//2) // SCALE
        assert (hi * scale6 + SCALE//2) // SCALE == rounded
        # Select the first residue whose value rounds to the reported maximum.
        residue = min(r for v, r in data if (v[0]*scale6+SCALE//2)//SCALE == rounded)
        one = ((1 << ((h-1)//2)) + (1 << (h//2))) / 2
        print(h, n//2, n//2+1, max(h, 2), one, n//2,
              f'{rounded/scale6:.6f}', residue, max(v[2] for v, _ in data))


def unshift(x, b, n):
    y = 0
    for i in range(0, n, b):
        y ^= x >> i
    return y


def cyclic(z, order):
    return min(z % order, -z % order)


def gadget_table():
    print('n a b k d pairs accepted antichain_minor')
    for n in range(12, 25):
        mod, k = 1 << n, n // 2
        a, b = (30*n+32)//64, (27*n+32)//64
        d = min(k, b)//3
        start = n - 3*d
        width = 2*((1 << (n-a)) - 1)
        inverse2 = 1 + mod//2
        base = sum((1 << j) + (1 << (j-b)) for j in range(start, n, 3))
        stride = -base % mod
        accepted = 0
        xwords = []
        for p in range(1 << d):
            row = []
            for q in range(1 << d):
                wl, wh = p, q
                for i, j in enumerate(range(start, n, 3)):
                    x, y = (p >> i) & 1, (q >> i) & 1
                    wl |= (x + 2*y) << j
                    wh |= ((1^x) + 2*(x^y)) << j
                xl, xh = inverse2*wl % mod, inverse2*wh % mod
                vl = -unshift(inverse2*xl % mod, b, n) % mod
                vh = -unshift(inverse2*xh % mod, b, n) % mod
                ok = cyclic(vh-vl-stride, mod) <= width
                assert ok == (p & q == 0)
                accepted += ok
                row.append((xl, xh))
            xwords.append(row)
        for p in range(1 << d):
            for q in range(1 << d):
                for side, own in ((0, xwords[p][0]), (1, xwords[0][q])):
                    z = xwords[p][q][side]
                    assert z ^ xwords[p][0][side] ^ xwords[0][q][side] ^ xwords[0][0][side] == 0
                    assert (z ^ own[side]) % (1 << (n-k)) == 0
        assert accepted == 3**d
        print(n, a, b, k, d, 4**d, accepted, comb(d, d//2))


def mod3_table():
    print('n k d mod3_pairs accepted')
    for n in [*range(12,25), 64,96,128]:
        order = 1 << n
        a,b = (30*n+32)//64, (27*n+32)//64
        def dim(k):
            return max(0, min((2*b-n+k)//4, (n-k-b)//2))
        k = max(range(1,n//2+1), key=dim)
        d = dim(k)
        pos = [n-k+4*i for i in range(d)]
        # The low private tags add 3*(1+2^b)*tag in Y.
        tags = [sum(((u >> i) & 1) << (2*i) for i in range(d))
                for u in range(1 << d)]
        top = [sum(((u >> i) & 1) << j for i,j in enumerate(pos))
               for u in range(1 << d)]
        inv1 = pow(3*(1+(1<<b)), -1, order)
        inv2 = 1 + order//2
        stride = (sum(1 << (j-b) for j in pos) * pow(3,-1,order)) % order
        width = 2*((1 << (n-a))-1)
        accepted = 0
        for p in range(1 << d):
            for q in range(1 << d):
                wl = top[p] | (top[q] << 1) | ((3*tags[p]) << b)
                wh = (top[-1] ^ top[p]) | ((top[p] ^ top[q]) << 1) | ((3*tags[q]) << b)
                xl,xh = inv2*wl % order, inv2*wh % order
                vl = inv1*unshift(inv2*xl % order,b,n) % order
                vh = inv1*unshift(inv2*xh % order,b,n) % order
                ok = cyclic(vh-vl-stride,order) <= width
                assert ok == ((p & q).bit_count() % 3 == 0)
                accepted += ok
        assert accepted == sum(comb(d,j)*3**(d-j) for j in range(0,d+1,3))
        print(n,k,d,4**d,accepted)


def envelope_check():
    for n in range(3, 9):
        b = (27*n+32)//64
        mask = (1 << n)-1
        for odd in range(3, 1 << n, 4):
            y = [unshift(odd*x & mask, b, n) for x in range(1 << n)]
            for v in range(1, 1 << n):
                lowest = (v & -v).bit_length()-1
                wanted = 0
                for i in range(n):
                    top = i + ((n-1-i)//b)*b
                    if top >= 2 and lowest <= top:
                        wanted |= 1 << i
                actual = 0
                for x, z in enumerate(y):
                    actual |= z ^ y[x ^ v]
                assert actual & wanted == wanted
                if lowest >= 2:
                    assert actual == wanted
    print('all-base derivative envelopes verified, n=3..8')


def squares_check():
    # Exhaust all 1,344 affine permutations in dimension three, both orbits
    # of four distinct points, and a nonlinear four-element word partition.
    order = 8
    groups = [((3*x) % order) >> 2 for x in range(order)]
    edges = [(a,b) for a in range(order) for b in range(order)
             if a != b and groups[a] == groups[b]]
    left = [(a,b,c,d) for a,b in edges for c,d in edges if len({a,b,c,d}) == 4]
    counts = [0,0]
    maps = 0
    collision_moments = [0, 0]
    for basis in permutations(range(1,order), 3):
        if rank_bits(basis) != 3:
            continue
        linear = [((basis[0] if i & 1 else 0) ^ (basis[1] if i & 2 else 0)
                   ^ (basis[2] if i & 4 else 0)) for i in range(order)]
        for offset in range(order):
            maps += 1
            right = [groups[y ^ offset] for y in linear]
            collisions = sum(right[a] == right[b] for a,b in edges)
            collision_moments[0] += collisions
            collision_moments[1] += collisions**2
            for a,b,c,d in left:
                if right[a] == right[c] and right[b] == right[d]:
                    counts[int(bool(a^b^c^d))] += 1
    sums = [sum((a^b)==d for a,b in edges) for d in range(order)]
    dep = sum(v*v for v in sums) - 2*len(edges)
    generic = len(edges)*(len(edges)-4*3+2) - dep
    for count, half, orbit in zip(counts, (dep,generic), (8*7*6,8*7*6*4)):
        assert Fraction(count, maps) == Fraction(half**2, orbit)
    mean_collisions = Fraction(len(edges)**2, order*(order-1))
    shared_vertex = 4*Fraction((order*3*2)**2, order*(order-1)*(order-2))
    assert Fraction(collision_moments[0],maps) == mean_collisions
    assert Fraction(collision_moments[1],maps) == (
        2*mean_collisions + shared_vertex + Fraction(sum(counts),maps))
    print('mean affine squares by orbit:', *(str(Fraction(v,maps)) for v in counts))


if __name__ == '__main__':
    lift_table()
    gadget_table()
    mod3_table()
    envelope_check()
    squares_check()
