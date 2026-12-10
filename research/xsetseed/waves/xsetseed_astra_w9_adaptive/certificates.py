"""Physical interval gadgets. All word operations use Python integers."""
from itertools import product
from math import comb
from random import Random
import argparse
import json


def shifts(n):
    return (30*n+32)//64, (27*n+32)//64


def unshift(w, b, n):
    out = w
    for shift in range(b, n, b):
        out ^= w >> shift
    return out


def circular(z, order):
    return min(z % order, -z % order)


def square_certificate(k):
    n, q, r1, r2 = 64, 8191, 1, 32
    order = 1 << n
    a, b = shifts(n)
    B = 1 << b
    W = 2*((1 << (n-a))-1)
    h = min(k, n-2*b)
    c = k-h
    size = 1 << h
    inv1 = ((B*r2+r1)*pow(q, -1, B*B)) % (B*B) + B*B
    p2 = (q*inv1-B*r2-r1)//(B*B)
    p1 = B*p2+r2
    # Check the finite Wave 8 constant-prefix exclusion as well.
    for v in range(1, q):
        x, y = v*(p1+p2) % q, v*(p1-p2) % q
        assert not all((t << (a//4))//q in (0, (1 << (a//4))-1) for t in (x, y))
    for t in range(1-size, size):
        first_x = -p2*t*pow(p1, -1, q) % q
        for x in range(first_x-((first_x+2*size)//q)*q, 2*size, q):
            if abs(x) < 2*size and (x or t):
                assert ((q*inv1+p2)*t+p1*x) % (q*size)
    d = h//3
    first = n-k-b
    step = sum(1 << (3*i+c) for i in range(d))
    stride = (inv1*(step << first)+W//2) % order
    k2 = 1+(1 << (n-1))
    inv2 = pow(k2, -1, order)
    # Integer upper bound for physical error using |dx| < 2^(k+1), |dy| < 2^h.
    err_num = order*(2*r1*B + B*r2+r1)
    err_den = B*B*q
    err = (err_num+err_den-1)//err_den
    spacing = (1 << (n-k))//q
    assert spacing-err-W//2 > W

    def pack(word):
        return sum(((word >> (2*i)) & 3) << (3*i+c+1) for i in range(d))

    def side_points(right):
        points = []
        for label in range(4**d):
            a1 = pack(label) ^ (step if right else 0)
            y0 = a1 << first
            xlow = (k2*(y0 ^ (y0 >> b))) % (1 << (n-k))
            for top in range(1 << k):
                raw = (inv2*(xlow + (top << (n-k)))) % order
                v = inv1*unshift(raw, b, n) % order
                points.append(((v-stride*right) % order, label))
        points.sort()
        assert all(p[0] != r[0] for p, r in zip(points, points[1:]))
        return points

    left, right = side_points(0), side_points(1)
    from bisect import bisect_left, bisect_right
    def min_gap(records):
        return min((records[(i+1)%len(records)][0]-v) % order
                   for i,(v,_) in enumerate(records))
    same_side_gap = min(min_gap(left),min_gap(right))
    assert same_side_gap >= spacing-err > W
    coords = [v for v, _ in right]
    edges = set()
    for v, l in left:
        for start, end in ((v-W, v+W), (v-W-order, v+W-order), (v-W+order, v+W+order)):
            for index in range(bisect_left(coords, start), bisect_right(coords, end)):
                s, r = right[index]
                assert circular(s-v, order) == W//2
                edges.add((l, r))
    for l,r in product(range(4**d), repeat=2):
        assert ((l,r) in edges) == all(((l^r) >> (2*i)) & 3 != 2 for i in range(d))
    assert len(edges) == 12**d

    # In the physical encoding a conflict is L xor R = 2.
    cube = [(axis, v) for axis in range(3) for v in range(8) if not (v >> axis)&1]
    def cube_word(axis, v, right):
        letters = []
        for i in range(3):
            bit = (v >> i)&1
            if right:
                symbol = (3 if i == axis else bit ^ 1) ^ 2
            else:
                symbol = 2 if i == axis else bit
            letters.append(symbol)
        return sum(z << (2*i) for i,z in enumerate(letters))
    for ax, v in cube:
        for bx, w in cube:
            meets = bool({v, v | (1<<ax)} & {w, w | (1<<bx)})
            assert meets == ((cube_word(ax,v,False), cube_word(bx,w,True)) in edges)
    print(json.dumps(dict(test="square", n=n, k=k, h=h, d=d, inv1=inv1, stride=stride,
                          min_false_distance_bound=spacing-err-W//2, min_same_side_gap=same_side_gap, W=W,
                          completions_per_side=len(left), tested=16**d, positives=len(edges))))


def mod15(n):
    order = 1 << n
    a, b = shifts(n)
    B = 1 << b
    k = b
    start = n-k
    last = min(start+min(k,b)-3, n-a+b+2)
    d = max(0, (last-start)//4+1)
    k1 = 15*(1+B)
    k2 = 1+(order//2)
    inv1, inv2 = pow(k1, -1, order), pow(k2, -1, order)
    W = 2*((1 << (n-a))-1)
    base = start-b
    C = sum(1 << (base+4*i) for i in range(d))
    stride = C*pow(15, -1, order) % order
    rng = Random(15000+n)
    if d <= 8:
        pairs = product(range(1 << d), repeat=2)
    else:
        pairs = [(rng.randrange(1 << d), rng.randrange(1 << d)) for _ in range(8192)]
        for weight in range(d+1):
            for _ in range(32):
                x = sum(1 << i for i in rng.sample(range(d), weight))
                pairs.append((x, (1 << d)-1))
    def spread(z):
        return sum(((z >> i)&1) << (4*i) for i in range(d))
    ones = spread((1 << d)-1)
    def words(x, y, active):
        wl = ((2*active ^ 3*x ^ y) << start) | ((6*active ^ 4*x) << base)
        wh = ((3*active ^ x ^ 7*y) << start) | ((6*active ^ 4*y) << base)
        wl |= ((4*active ^ 6*x) << base) >> b
        wh |= ((5*active ^ 2*y) << base) >> b
        return k2*wl % order, k2*wh % order

    support = 0
    for i in range(d):
        bit = 1 << (4*i)
        active = 0
        for px, qy in product((0,1), repeat=2):
            xl,xh = words(bit*px,bit*qy,bit)
            yl,yh = (unshift(inv2*v % order,b,n) for v in (xl,xh))
            assert yh-yl == (1+B)*(bit << base)*(1+4*px*qy)
            active |= yl | yh
        assert not active & support
        support |= active
    assert 4*C < 15*W and order-4*C > 15*W
    tested = positives = wrapped = 0
    for p,q in pairs:
        x, y = spread(p), spread(q)
        xl,xh = words(x,y,ones)
        yl, yh = (unshift(inv2*v % order, b, n) for v in (xl, xh))
        U = spread(p&q) << base
        assert yh-yl == (1+B)*(C+4*U)
        accepted = circular(inv1*(yh-yl)-stride, order) <= W
        weight = (p&q).bit_count()
        assert accepted == (weight % 15 == 0)
        tested += 1
        positives += accepted
        wrapped += accepted and weight >= 15
    if d <= 8:
        assert positives == sum(comb(d,j)*3**(d-j) for j in range(0,d+1,15))
    print(json.dumps(dict(test="mod15", n=n, k=k, d=d, pairs=tested, positives=positives,
                          positive_weight_at_least_15=wrapped, certified_pairs=4**d)))


def alternating(k):
    n = 64
    a,b = shifts(n)
    order = 1 << n
    inv2 = 1+(order//2)
    N = 1 << k
    S = 1 << (n-2*k)
    W = 2*((1 << (n-a))-1)
    first, last = [], []
    for top in range(N):
        endpoints = []
        for p in (0,N-1):
            y0 = p*S
            x = (inv2*(y0 ^ (y0 >> b))) % (1 << (n-k))
            raw = (inv2*(x | (top << (n-k)))) % order
            y = unshift(raw,b,n)
            assert y == unshift(top << (n-k),b,n) + p*S
            endpoints.append(y)
        first.append(endpoints[0])
        last.append(endpoints[1])
    gaps = [S] + [(first[(j+1)%N]-last[j])%order for j in range(N)]
    minimum = min(S//2, min(gaps)-S//2)
    assert minimum > W
    print(json.dumps(dict(test="alternating",n=n,k=k,points_per_side=N*N,
                          minimum_cross_distance=minimum,W=W,pairs=0,
                          empty_intervals_required=N*N)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    for n in ([64] if args.quick else [*range(12,25), 64,96,128,160,320]):
        mod15(n)
    coeff = [sum((-1)**(i-j)*comb(i,j) for j in range(0,i+1,15)) for i in range(17)]
    ranks = {p:sum(comb(16,i) for i,v in enumerate(coeff) if v%p) for p in (2,3,5)}
    assert ranks == {2:65520,3:65519,5:65519}
    print(json.dumps(dict(test="field_ranks", d=16, ranks=ranks)))
    for k in ([9] if args.quick else [9,10,11]):
        square_certificate(k)
        alternating(k)
