"""Scaled one-window join, exact affine-chart checks and two-band raw guards."""

from itertools import product
from random import Random
from math import log2


def ax(z, nbits):
    return z ^ (z >> nbits)


def unax(z, shift, n):
    while shift < n:
        z = ax(z, shift)
        shift *= 2
    return z


def values(origin, directions):
    words = [origin]
    for v in directions:
        words += [w ^ v for w in words]
    return words


def put(basis, vector):
    while vector:
        i = vector.bit_length() - 1
        if i not in basis:
            basis[i] = vector
            return True
        vector ^= basis[i]
    return False


def combine(vectors, bits):
    word = 0
    while bits:
        bit = bits & -bits
        word ^= vectors[bit.bit_length() - 1]
        bits -= bit
    return word


def kernel(columns):
    pivots = {}
    out = []
    for i, column in enumerate(columns):
        v, combo = column, 1 << i
        while v:
            pos = v.bit_length() - 1
            if pos not in pivots:
                pivots[pos] = (v, combo)
                break
            w, mask = pivots[pos]
            v ^= w
            combo ^= mask
        if not v:
            out.append(combo)
    return out


def split(directions, n, k):
    low = (1 << (n - k)) - 1
    u = kernel([(v >> n) & low for v in directions])[:k]
    v = kernel([w & low for w in directions])[:k]
    assert len(u) == len(v) == k
    shared = [combine(u, c & ((1 << k) - 1)) for c in kernel(u + v)]
    pivots = {}
    for b in shared:
        assert put(pivots, b)
    parts = [shared]
    for source in (u, v, [1 << i for i in range(n)]):
        parts.append([b for b in source if put(pivots, b)])
    return [[combine(directions, b) for b in part] for part in parts]


def centered(z, m):
    return (z + m // 2) % m - m // 2


def grid(m, radius, coeff, digit):
    if coeff is None:
        axes = [(1, m, radius)]
    else:
        u, v = (m * digit, 0), (-coeff * digit, radius)
        dot = lambda x, y: x[0] * y[0] + x[1] * y[1]
        while True:
            if dot(v, v) < dot(u, u):
                u, v = v, u
            norm = dot(u, u)
            multiple = (2 * dot(u, v) + norm) // (2 * norm)
            if 2 * abs(dot(u, v)) <= norm:
                break
            v = (v[0] - multiple * u[0], v[1] - multiple * u[1])
        det = u[0] * v[1] - v[0] * u[1]
        sign = 1 if det > 0 else -1
        axes = [
            (sign * power * digit, abs(det), radius * digit * (abs(w[0]) + abs(w[1])))
            for power, w in ((v[1], v), (-u[1], u))
        ]
    bins = [1 << max(0, (den // rad).bit_length() - 1) for _, den, rad in axes]

    def index(x):
        return tuple((mult * x % den) * count // den for (mult, den, _), count in zip(axes, bins))

    def nearby(key):
        return product(*(sorted({(v + d) % m for d in (-1, 0, 1)}) for v, m in zip(key, bins)))

    return index, nearby


def compare(n, family, keep_high, rng, planted=True):
    a, b = (30 * n + 32) // 64, (27 * n + 32) // 64
    k = max(1, min(n - 2 * b, round(0.13 * n)))
    mask = (1 << n) - 1
    P = (53 * n + 32) // 64
    shift = n - k - 2 * b
    cut = min(n - k, P + shift)
    m = 1 << cut
    den = rng.choice([1, 3, 5, 7])
    num = rng.choice([-5, -3, 1, 3, 7])
    inv = (num * pow(den, -1, 1 << P) % (1 << P)) | (rng.getrandbits(n - P) << P)
    first, second, stride = pow(inv, -1, 1 << n), rng.getrandbits(n) | 1, rng.getrandbits(n)
    inv2 = pow(second, -1, 1 << n)

    def forward(u):
        return second * ax((first * ax(u, a)) & mask, b) & mask

    seed = rng.getrandbits(n)
    if n == 12 and family == "shared":
        stride = 0
    origin = forward(seed) | (forward((seed + stride) & mask) << n)
    if not planted:
        origin ^= 1 << n
    if family == "dense":
        basis = {}
        while len(basis) < n:
            put(basis, rng.getrandbits(2 * n))
        directions = list(basis.values())
    elif family == "singular":
        directions = [(1 << (2 * i)) for i in range(n)]
    else:
        directions = [(1 + (1 << n)) << i for i in range(n)]
    shared, left, right, outer = split(directions, n, k)
    in_kernel = {}
    for col in directions:
        put(in_kernel, col)
    reference = set()
    for u in range(mask + 1):
        z = (forward(u) | (forward((u + stride) & mask) << n)) ^ origin
        while z and z.bit_length() - 1 in in_kernel:
            z ^= in_kernel[z.bit_length() - 1]
        if z == 0:
            reference.add(u)
    lo = (1 << (n - k)) - 1
    lo2, lo1 = shift, shift + b
    clear = lo ^ ((((1 << k) - 1) << lo1) | (((1 << k) - 1) << lo2))
    rho = [centered(den * inv, 1 << (cut - s)) for s in (lo1, lo2)]
    widths = [(1 << k) - 1] * 2
    radius = den * 2 * ((1 << (n - a)) - 1) + abs(rho[1]) * (widths[1] << lo2)
    if not keep_high:
        radius += abs(rho[0]) * (widths[0] << lo1)
    coeff = (rho[0] << lo1) % m if keep_high else None
    index, nearby = grid(m, radius, coeff, max(widths))

    def anchor(x):
        return den * inv * (unax((inv2 * x) & lo, b, n) & clear)

    output = set()
    for base in values(origin, outer):
        buckets = {}
        for l in values(0, left):
            buckets.setdefault(index(anchor((base ^ l) & mask)), []).append(l)
        for h in values(0, right):
            for cell in nearby(index(anchor((base ^ h) >> n) - den * stride)):
                for l in buckets.get(cell, ()):
                    for word in values(base ^ l ^ h, shared):
                        x, y = word & mask, word >> n
                        u = unax(inv * unax(inv2 * x & mask, b, n) & mask, a, n)
                        if forward((u + stride) & mask) == y:
                            assert u not in output
                            output.add(u)
    assert output == reference
    return len(output)


def guards():
    rng = Random(11931)
    for n in (64, 128, 256):
        a, b = (30 * n + 32) // 64, (27 * n + 32) // 64
        k = round(0.1299884 * n)
        j = n - 2 * b
        s = j - k
        q = n - k - a
        p = a + q
        # Include both signs and dense arbitrary top digits.
        guard = max(5, round(12.4 * n / 64))
        t = j + guard
        d = q - t
        assert d > 0
        for den in (1, 3, 5):
            for _ in range(320):
                c = rng.randrange(-(1 << (guard - 4)), 1 << (guard - 4)) | 1
                h = rng.randrange(-(1 << (a + guard - b - 4)), 1 << (a + guard - b - 4))
                m = 1 << n
                inv = (
                    (c + (h << b) + (rng.getrandbits(n - 2 * b) << (2 * b))) * pow(den, -1, m)
                ) % m
                first = pow(inv, -1, m)
                unit = rng.getrandbits(n) | 1
                unit_inv = pow(unit, -1, m)
                u, G = rng.getrandbits(n), rng.getrandbits(n)

                def opts(seed, offset, end):
                    v = ax(seed, a)
                    y = first * v % m
                    out = unit * ax(y, b) % m
                    low = (1 << (n - k)) - 1
                    canonical = unax((unit_inv * (out & low)) & low, b, n) & ((1 << end) - 1)
                    cleared = canonical & ~((((1 << k) - 1) << s) | (((1 << k) - 1) << (s + b)))
                    mod = 1 << end
                    step = 1 << offset
                    center = den * inv * cleared % mod
                    rad = sum(
                        abs(centered(den * inv, 1 << (end - i))) * (((1 << k) - 1) << i)
                        for i in (s, s + b)
                        if i < end
                    )
                    # Complete inverse images of a scaled interval, split at raw-tag boundaries.
                    tags = set()
                    for w in range(-1, den + 2):
                        left = (center - rad + w * mod) // (den * step)
                        right = (center + rad + w * mod) // (den * step)
                        tags.update(z % (mod // step) for z in range(left, right + 1))
                    assert (v >> offset) & ((1 << d) - 1) in tags
                    assert len(tags) <= 2 * den
                    return tags

                lows, highs = opts(u, t, q), opts(u, a + t, p)
                predicted = {
                    (((lo ^ hi) + (G >> t) + e) ^ (hi + (G >> (a + t)) + f)) & ((1 << d) - 1)
                    for lo, hi, e, f in product(lows, highs, (0, 1), (0, 1))
                }
                actual = ax((u + G) % m, a) >> t & ((1 << d) - 1)
                assert actual in predicted & opts((u + G) % m, t, q)
        print("two-band guards", n, k, d, 960)


def native_slices():
    n, a, b, k, P = 64, 30, 27, 8, 53
    mask = (1 << n) - 1
    low = (1 << (n - k)) - 1
    s2 = n - k - 2 * b
    s1 = s2 + b
    mod = 1 << min(n - k, P + s2)
    clears = low ^ ((((1 << k) - 1) << s2) | (((1 << k) - 1) << s1))
    rng = Random(15734)
    for den, num, keep in (
        (3, -5, False),
        (31, 65, False),
        (5, (1 << 16) + 1, True),
        (1, -(1 << 22) + 1, True),
    ):
        inv = (num * pow(den, -1, 1 << P) % (1 << P)) | (rng.getrandbits(n - P) << P)
        first = pow(inv, -1, 1 << n)
        K = rng.getrandbits(n) | 1
        inv2 = pow(K, -1, 1 << n)
        G = rng.getrandbits(n)
        seed = rng.getrandbits(n)

        def forward(u):
            return K * ax(first * ax(u, a) & mask, b) & mask

        def backward(x):
            return unax(inv * unax(inv2 * x & mask, b, n) & mask, a, n)

        def anchor(x):
            return den * inv * (unax(inv2 * x & low, b, n) & clears)

        origin = forward(seed) | (forward((seed + G) & mask) << n)
        left = values(0, [rng.getrandbits(n) | ((1 << i) << (2 * n - k)) for i in range(k)])
        right = values(0, [(rng.getrandbits(n) << n) | ((1 << i) << (n - k)) for i in range(k)])
        r1 = centered(den * inv, mod >> s1)
        r2 = centered(den * inv, mod >> s2)
        digit = (1 << k) - 1
        radius = den * 2 * ((1 << (n - a)) - 1) + digit * (abs(r2) << s2)
        if not keep:
            radius += digit * (abs(r1) << s1)
        index, nearby = grid(mod, radius, (r1 << s1) % mod if keep else None, digit)
        buckets = {}
        for x in left:
            buckets.setdefault(index(anchor((origin ^ x) & mask)), []).append(x)
        expected, found = set(), set()
        tested = 0
        for y in right:
            z = origin ^ y

            def check(x):
                word = z ^ x
                u = backward(word & mask)
                return u if forward((u + G) & mask) == word >> n else None

            expected.update(u for x in left if (u := check(x)) is not None)
            for key in nearby(index(anchor(z >> n) - den * G)):
                xs = buckets.get(key, ())
                tested += len(xs)
                found.update(u for x in xs if (u := check(x)) is not None)
        assert found == expected and seed in found and tested < len(left) * len(right)
        print("64-bit slice", den, num, keep, tested, len(left) * len(right), len(found))


if __name__ == "__main__":
    rng = Random(11003)
    for n in (12, 14, 16):
        print(
            "full seed comparisons",
            n,
            [
                compare(n, f, keep, rng)
                for f in ("dense", "singular", "shared")
                for keep in (False, True)
            ],
        )
    empty = [compare(12, "shared", kept, rng, planted=False) for kept in (False, True)]
    assert empty == [0, 0]
    print("empty full graphs", empty)
    guards()
    native_slices()
