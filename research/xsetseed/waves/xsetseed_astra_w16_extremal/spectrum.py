"""Exact spectra for radical predicates, symmetric and Hermitian matrices, and derangements."""

from collections import Counter
from fractions import Fraction as F
from functools import cache
from itertools import combinations, permutations, product
from math import comb, factorial, prod


@cache
def flats(m):
    todo = [frozenset([0])]
    seen = set(todo)
    for v in todo:
        for x in range(1, 1 << m):
            w = v | {j ^ x for j in v}
            if w not in seen:
                seen.add(w)
                todo.append(w)
    return tuple(todo)


def dimension(v):
    return len(v).bit_length() - 1


def mob(k):
    return (-1) ** k * 2 ** comb(k, 2)


@cache
def radical_char(m, T, U, r):
    d = dimension(U)
    s = d + r
    if 0 in T and s > m:
        return F(0)
    perpendicular = {
        v for v in range(1 << m) if all((u & v).bit_count() % 2 == 0 for u in U)
    }
    total = F(0)
    for W in flats(m):
        w = dimension(W)
        if W & (T - {0}) or (0 in T and w != s):
            continue
        for V in flats(m):
            if V <= W and V <= perpendicular:
                total += mob(w - dimension(V)) * F(len(V), 1 << m) ** s
    return total


def add(a, b):
    r = [F(0)] * max(len(a), len(b))
    for i, v in enumerate(a):
        r[i] += v
    for i, v in enumerate(b):
        r[i] += v
    return r


def mul(a, b):
    r = [F(0)] * (len(a) + len(b) - 1)
    for i, u in enumerate(a):
        for j, v in enumerate(b):
            r[i + j] += u * v
    return r


@cache
def P(k):
    return prod(1 - F(1, 2**j) for j in range(1, k + 1))


def limiting_polys(m, T, parity):
    assert 0 in T
    terms = Counter()
    for U in flats(m):
        d = dimension(U)
        h = [radical_char(m, T, U, i) for i in range(m - d + 1)]
        poly, basis = [F(0)], [F(1)]
        for i in range(len(h)):
            e = (parity - d - i) % 2
            p = sum(
                h[i + s] * F(1, 2 ** comb(s, 2)) / P(s) for s in range(e, len(h) - i, 2)
            )
            factor = p * F((-1) ** i, 2 ** comb(i, 2)) / P(i)
            poly = add(poly, [factor * a for a in basis])
            basis = mul(basis, [1, -(2**i)])
        for i, c in enumerate(mul(poly, poly)):
            terms[d, i] += 2 ** (d * (d + 1) // 2) * c
    return terms


@cache
def products(x, bits=34):
    o = prod(1 - F(1, 2 * 4**i) for i in range(bits))
    olo = o * (1 - F(2, 3 * 4**bits))
    p = prod(1 - x / 4**i for i in range(bits))
    return olo**2 / p, o**2 / (p * (1 - F(4, 3) * x / 4**bits))


def bracket(terms, x):
    bot = top = F(0)
    for (d, i), a in terms.items():
        lo, hi = products(x / 2 ** (1 + i))
        lo *= a * x**d
        hi *= a * x**d
        bot += min(lo, hi)
        top += max(lo, hi)
    return bot, top


def representatives(m):
    v = 1 << m
    maps = [[x ^ (((x >> i) & 1) << ((i + 1) % m)) for x in range(v)] for i in range(m)]
    seen = set()
    for mask in range(1, 1 << v, 2):
        if mask in seen:
            continue
        orbit = [mask]
        seen.add(mask)
        for a in orbit:
            for g in maps:
                nxt = sum(1 << g[i] for i in range(v) if (a >> i) & 1)
                if nxt not in seen:
                    seen.add(nxt)
                    orbit.append(nxt)
        yield frozenset(i for i in range(v) if (mask >> i) & 1), len(orbit)


@cache
def nonzero_quotient(m, d, coefficients, x, depth):
    # Normalize radical moments by O. Equal subspace observables share the recurrence.
    scale = 1 << 72
    err = 5 * (depth + 3)
    rho = x / 2
    tail = 15
    h = [
        sum(c * F(1, 2 ** ((m - v) * (d + i))) for v, c in coefficients)
        for i in range(depth + tail + 1)
    ]
    p = [F(1, 2 ** comb(j, 2)) / P(j) for j in range(tail)]
    L = [
        [
            round(scale * sum(p[j] * h[i + j] for j in range(e, tail, 2)))
            for i in range(depth + 1)
        ]
        for e in range(2)
    ]
    accum = [F(0), F(0)]
    rank_weight = F(1)
    for k in range(depth + 1):
        for e in range(2):
            upper = F(abs(L[(e - d) % 2][0]) + err, scale)
            accum[e] += rank_weight * upper**2
        L = [
            [
                a - (b + (1 << k) // 2) // (1 << k)
                for a, b in zip(L[e][:-1], L[e ^ 1][1:])
            ]
            for e in range(2)
        ]
        rank_weight *= rho / (1 - F(1, 4 ** (k + 1)))
    o_upper = prod(1 - F(1, 2 * 4**i) for i in range(34))
    rank_tail = F(75, 2) * rho ** (depth + 1) / (1 - rho)
    return tuple(a * o_upper**2 + rank_tail for a in accum)


def nonzero_mask_upper(T, x, depth=90):
    m = 4
    accum = [F(0), F(0)]
    for U in flats(m):
        d = dimension(U)
        per = {v for v in range(1 << m) if all((u & v).bit_count() % 2 == 0 for u in U)}
        cc = Counter()
        for W in flats(m):
            if W & T:
                continue
            for V in flats(m):
                if V <= W and V <= per:
                    cc[dimension(V)] += mob(dimension(W) - dimension(V))
        coefficients = tuple(sorted((i, c) for i, c in cc.items() if c))
        upper = nonzero_quotient(m, d, coefficients, x, depth)
        factor = 2 ** (d * (d + 1) // 2) * x**d
        for e in range(2):
            accum[e] += factor * upper[e]
    return max(accum)


def mask_audit():
    count = encodings = nonlinear = 0
    x = F(37, 25)
    best = None
    for T, size in representatives(4):
        count += 1
        encodings += size
        for e in range(2):
            t = limiting_polys(4, T, e)
            if T in flats(4) and dimension(T) == 2:
                assert bracket(t, x)[0] > 1
                continue
            assert bracket(t, x)[1] < 1
            if T not in flats(4):
                nonlinear += 1
                # Separate the leading nonlinear orbit from every other nonlinear orbit.
                if T == frozenset(range(5)):
                    assert (
                        bracket(t, F(1481961, 1000000))[1] < 1
                        and bracket(t, F(1481962, 1000000))[0] > 1
                    )
                    best = t
                else:
                    assert bracket(t, F(1481962, 1000000))[1] < 1
    assert best and encodings == 32768
    more = 0
    for decorated, size in representatives(4):
        T = decorated - {0}
        if T:
            assert nonzero_mask_upper(T, F(1481962, 1000000)) < 1
            more += size
    assert more == 32767
    print(
        "nonempty masks, GL orbits, nonlinear zero-containing parity comparisons:",
        encodings + more,
        2 * count - 1,
        nonlinear,
    )


def nullity_thresholds():
    for m, e, y in ((1, 1, F(3, 2)), (2, 0, F(13, 10)), (3, 1, F(6, 5))):
        poly, basis = [F(0)], [F(1)]
        for i in range(m + 1):
            init = sum(
                F(1, 2 ** comb(s, 2)) / P(s) for s in range((e - i) % 2, m - i + 1, 2)
            )
            a = init * F((-1) ** i, 2 ** comb(i, 2)) / P(i)
            poly = add(poly, [a * b for b in basis])
            basis = mul(basis, [1, -(2**i)])
        terms = {(0, i): v for i, v in enumerate(mul(poly, poly))}
        assert y ** (m + 1) > 2 and bracket(terms, y)[1] < 1
    return 3


def transform(v):
    a = list(v)
    step = 1
    while step < len(a):
        for j in range(0, len(a), 2 * step):
            for i in range(j, j + step):
                x, y = a[i], a[i + step]
                a[i], a[i + step] = x + y, x - y
        step *= 2
    return a


def span(vs):
    U = {0}
    for v in vs:
        U |= {x ^ v for x in U}
    return U


def alternating_masks(t, m, T):
    pairs = list(combinations(range(t), 2))
    b = len(pairs)
    N = 1 << (b + t * m)

    def rows(x):
        return [(x >> (b + i * m)) % (1 << m) for i in range(t)]

    def value(x):
        links = [0] * t
        for h, (i, j) in enumerate(pairs):
            if (x >> h) & 1:
                links[i] ^= 1 << j
                links[j] ^= 1 << i
        a = rows(x)
        for v in range(1, 1 << t):
            c = y = 0
            for i in range(t):
                if (v >> i) & 1:
                    c ^= links[i]
                    y ^= a[i]
            if c == 0 and y in T:
                return 0
        return 1

    actual = transform([value(x) for x in range(N)])
    # For a closed branch kernel exactly W, invert over subspaces containing W.
    sub = flats(t)
    ctr = {}
    for W in sub:
        allowable = []
        for X in sub:
            if W <= X:
                ann = [
                    v
                    for v in range(1 << t)
                    if all(not ((u & v).bit_count() % 2) for u in X)
                ]
                rowbits = []
                for i, v in enumerate(ann):
                    for w in ann[i + 1 :]:
                        rowbits.append(
                            sum(
                                ((((v >> j) & (w >> k)) ^ ((v >> k) & (w >> j))) & 1)
                                << h
                                for h, (j, k) in enumerate(pairs)
                            )
                        )
                allowable.append((mob(dimension(X) - dimension(W)), span(rowbits)))
        ctr[W] = [
            sum(
                mu * len(struct)
                for mu, struct in allowable
                if all((freq & u).bit_count() % 2 == 0 for u in struct)
            )
            for freq in range(1 << b)
        ]
    for x, truth in enumerate(actual):
        a = rows(x)
        U = frozenset(span(a))
        d = dimension(U)
        D = span(sum(((a[i] >> j) & 1) << i for i in range(t)) for j in range(m))
        ans = F(0)
        for W in sub:
            if D <= W:
                ans += ctr[W][x % (1 << b)] * radical_char(m, T, U, dimension(W) - d)
        assert truth == ans * (1 << (m * t))
    return N


def modrank(a, q):
    b = [list(row) for row in a]
    rk = 0
    det = 1
    for j in range(len(b)):
        pos = next((i for i in range(rk, len(b)) if b[i][j] % q), None)
        if pos is None:
            continue
        if pos != rk:
            b[rk], b[pos] = b[pos], b[rk]
            det = -det
        h = b[rk][j] % q
        det = det * h % q
        for i in range(rk + 1, len(b)):
            v = b[i][j] * pow(h, -1, q) % q
            b[i] = [(x - v * y) % q for x, y in zip(b[i], b[rk])]
        rk += 1
    return rk, det % q


def odd_symmetric(t, q):
    import numpy as np

    slots = [(i, j) for i in range(t) for j in range(i, t)]
    domain = list(product(range(q), repeat=len(slots)))
    N = len(domain)

    def mat(v, dual=False):
        a = [[0] * t for _ in range(t)]
        for w, (i, j) in zip(v, slots):
            a[i][j] = a[j][i] = w * (pow(2, -1, q) if dual and i != j else 1) % q
        return a

    def ns(u):
        return prod(1 - F(1, q**h) for h in range(1, u + 1, 2))

    live = np.asarray([v for v in domain if modrank(mat(v), q)[0] == t], dtype=np.int64)
    for v in domain:
        a = mat(v, True)
        r, _ = modrank(a, q)
        k = r // 2
        if r % 2:
            mag = (
                0
                if t % 2 == 0
                else F(1, q ** (k * t - k * (k - 1) + t - 2 * k)) * ns(t - 2 * k - 1)
            )
        else:
            mag = F(1, q ** (k * t - k * (k - 1))) * ns(t - 2 * k)
        hist = np.bincount(live @ np.asarray(v) % q, minlength=q)
        assert len(set(hist[1:])) == 1 and abs(int(hist[0] - hist[1])) == N * mag
    return N


def gaussian(n, k, q):
    if k < 0 or k > n:
        return 0
    return prod(q**n - q**i for i in range(k)) // prod(q**k - q**i for i in range(k))


def injection(m, e, q):
    return prod(1 - F(q**i, q**m) for i in range(e))


def character_histogram(points, live, q):
    import numpy as np

    pts = np.asarray(points, dtype=np.int64)
    rows = pts[live]
    hist = Counter()
    for start in range(0, len(pts), 64):
        phases = rows @ pts[start : start + 64].T % q
        hits = (phases == 1).sum(axis=0)
        assert all(np.array_equal((phases == j).sum(axis=0), hits) for j in range(2, q))
        hist.update(map(int, (phases == 0).sum(axis=0) - hits))
    return hist


def symmetric_measurements(q, m):
    t = 2
    points = list(product(range(q), repeat=3 + 2 * m))
    live = []
    for a, b, c, *measure in points:
        rows = [(a, b), (b, c), *zip(measure[::2], measure[1::2])]
        live.append(
            any((x * w - y * v) % q for (x, y), (v, w) in combinations(rows, 2))
        )

    def ns(n, r, split):
        k = r // 2

        def p(u):
            return prod(1 - F(1, q**i) for i in range(1, u + 1, 2))

        if r % 2:
            return (
                (-1) ** (k + 1) * F(q) ** (-(k + 1) * n + k * (k + 1)) * p(n - r)
                if n % 2
                else 0
            )
        sign = (-1) ** k if split else (-1) ** (k + n + 1)
        return sign * F(q) ** (-k * n + k * (k - 1)) * p(n - r)

    hist = Counter()
    for d in range(min(m, t) + 1):
        u, M = t - d, m - d
        h = d * (2 * t - d + 1) // 2
        pop = gaussian(m, d, q) * prod(q**t - q**i for i in range(d)) * q**h
        pol = [F(1)]
        for i in range(1, M + 1):
            pol = mul(pol, [F(1, q**i), 1])
        for r in range(u + 1):
            p = prod(1 - F(1, q**i) for i in range(1, r + 1, 2))
            total = gaussian(u, r, q) * q ** (r * (r + 1) // 2) * p
            for split in (True, False):
                frac = (
                    (1 + (1 if split else -1) * F(1, q ** (r // 2))) / 2
                    if r % 2 == 0
                    else int(split)
                )
                num = pop * total * frac
                if not num:
                    continue
                coef = (-1) ** d * F(q) ** (comb(d, 2) - m * d - h)
                coef *= sum(c * ns(u + s, r, split) for s, c in enumerate(pol))
                v = coef * len(points)
                assert v.denominator == num.denominator == 1
                hist[int(v)] += int(num)
    assert hist == character_histogram(points, live, q)
    return len(points)


def symmetric_identity():
    from importlib.util import module_from_spec, spec_from_file_location
    from pathlib import Path

    path = (
        Path(__file__).resolve().parents[1]
        / "xsetseed_astra_w15_carrypolytope"
        / "spectrum.py"
    )
    spec = spec_from_file_location("alternating_measurements", path)
    alt = module_from_spec(spec)
    spec.loader.exec_module(alt)
    count = 0
    for q, m, parity in product((2, 3, 4, 5, 7, 9), range(6), range(2)):
        for level in range(9):
            sym = alternating = F(0)
            for d in range(min(m + 1, level) + 1):
                k = level - d
                v = F(1, q**k)
                rank = v / prod(1 - F(1, q ** (2 * i)) for i in range(1, k + 1))
                if d <= m:

                    def c(w):
                        return prod(w + F(1, q**i) for i in range(1, m - d + 1))

                    weight = gaussian(m, d, q) * F(q) ** (3 * comb(d, 2) - 2 * m * d)
                    sym += (
                        rank * weight * ((1 + v) * c(v) ** 2 + (1 - v) * c(-v) ** 2) / 2
                    )
                coeff = alt.polynomial(m + 1 - d, (parity - d) % 2, q)
                alternating += (
                    rank
                    * alt.lift(m + 1, d, q)
                    * sum(a * v**i for i, a in enumerate(coeff)) ** 2
                )
            assert sym == alternating
            count += 1
    return count


def hermitian_finite(q, m):
    t, Q = 2, q * q
    # Quadratic extensions with X^2=X+1 over F2 and X^2=nonsquare otherwise.
    nr = (
        1
        if q == 2
        else next(i for i in range(2, q) if all(x * x % q != i for x in range(q)))
    )

    def times(a, b):
        x, y, z, w = a % q, a // q, b % q, b // q
        return (x * z + nr * y * w) % q + q * (
            (x * w + y * z + int(q == 2) * y * w) % q
        )

    def conj(a):
        x, y = a % q, a // q
        return (x + int(q == 2) * y) % q + q * (-y % q)

    points = list(product(range(q), repeat=4 + 4 * m))
    live = []
    for a, d, x, y, *measure in points:
        b = x + q * y
        extra = [i + q * j for i, j in zip(measure[::2], measure[1::2])]
        rows = [(a, b), (conj(b), d), *zip(extra[::2], extra[1::2])]
        live.append(
            any(times(x, w) != times(y, v) for (x, y), (v, w) in combinations(rows, 2))
        )

    def pop(n, r):
        return (
            gaussian(n, r, Q)
            * q ** (r * r)
            * prod(1 + F(-1, q) ** i for i in range(1, r + 1))
        )

    hist = Counter()
    for d in range(min(t, m) + 1):
        u = t - d
        h = t * t - u * u
        num = gaussian(m, d, Q) * prod(Q**t - Q**i for i in range(d)) * q**h
        H = [injection(m - d, e, Q) for e in range(u + 1)]
        for r in range(u + 1):
            avg = F(
                sum(y * pop(u - r, u - r - e) for e, y in enumerate(H)),
                q ** ((u - r) ** 2),
            )
            phase = r * u - comb(r, 2)
            coef = (
                F((-1) ** (d + phase), q ** (h + phase))
                * F(Q) ** (comb(d, 2) - m * d)
                * avg
            )
            v, count = len(points) * coef, num * pop(u, r)
            assert v.denominator == count.denominator == 1
            hist[int(v)] += int(count)
            H = [F(-1, q) ** e * (a - b) for e, (a, b) in enumerate(zip(H, H[1:]))]
    assert hist == character_histogram(points, live, q)
    return len(points)


@cache
def hermitian_radical_poly(q, m):
    Q = q * q
    v = F(-1, q)
    # Diagonalize H(e) -> v^e (H(e) - H(e+1)) on e=0,...,m.
    total = [F(0)] * (m + 1)
    row = [F(0)] * (m + 1)
    for e in reversed(range(m + 1)):
        for i in range(e + 1, m + 1):
            row[i] /= 1 - v ** (i - e)
        row[e] = injection(m, e, Q) - sum(row[e + 1 :])
        prob = F(q) ** (-e * e) / prod(1 - F(1, Q**i) for i in range(1, e + 1))
        for i in range(e, m + 1):
            total[i] += row[i] * prob
    return mul(total, total)


def hermitian_interval(q, m, z):
    Q, v = q * q, F(-1, q)
    y = z / q
    amp = F(0)
    for d in range(m + 1):
        weight = (
            gaussian(m, d, Q)
            * F(q) ** (d * d)
            * F(Q) ** (d * (d - 1) - 2 * m * d)
            * z ** (2 * d)
        )
        shift = F(1)
        for i, c in enumerate(hermitian_radical_poly(q, m - d)):
            amp += weight * c * shift
            shift *= 1 - y * v**i
    part = amp
    for i in range(52):
        part *= (1 + v ** (i + 1)) ** 2 / (1 - y * v**i)
    tail = F(1, q**52 * (q - 1))
    correction = (1 - tail) ** 2 * (1 - z * tail)
    assert part > 0
    return part * correction, part / correction


def hermitian_thresholds():
    z = F(13, 10)
    count = 0
    for q in range(2, 50):
        m = 1
        while m == 1 or q ** (2 * m - 1) <= 4000:
            if (q, m) != (2, 1):
                assert hermitian_interval(q, m, z)[1] < 1
                count += 1
            m += 1
    assert hermitian_interval(2, 1, F(1286783583, 10**9))[1] < 1
    assert hermitian_interval(2, 1, F(1286783584, 10**9))[0] > 1
    # Positivity of the paired ordinary-product denominator minus numerator.
    z = F(17, 12)
    den = mul([1, -z], [1, 0, z])
    num = mul([1, -2, 1], [1, 0, 2, 0, 1])
    coeff = [(den[i] if i < len(den) else 0) - num[i] for i in range(1, 7)]
    bern = [
        sum(coeff[i] * F(1, 2) ** i * comb(5 - i, j - i) for i in range(j + 1))
        for j in range(6)
    ]
    assert bern == [
        F(7, 12),
        F(17, 8),
        F(1823, 576),
        F(141, 64),
        F(119, 192),
        F(5, 576),
    ]
    return count


def permutation_spectrum(n):
    group = list(permutations(range(n)))
    deranged = [p for p in group if all(i != v for i, v in enumerate(p))]

    def cycle_type(p):
        unseen = set(range(n))
        lengths = []
        while unseen:
            i = next(iter(unseen))
            k = 0
            while i in unseen:
                unseen.remove(i)
                k += 1
                i = p[i]
            lengths.append(k)
        return tuple(sorted(lengths, reverse=True))

    reps = {cycle_type(p): p for p in group}

    @cache
    def paths(shape, base):
        if shape == base:
            return 1
        if not shape or (base and shape[0] < base[0]):
            return 0
        count = 0
        for i, size in enumerate(shape):
            if i + 1 == len(shape) or size > shape[i + 1]:
                smaller = shape[:i] + ((size - 1,) if size > 1 else ()) + shape[i + 1 :]
                count += paths(smaller, base)
        return count

    eigs = Counter()
    for shape in reps:
        dim = paths(shape, ())
        b = sum(
            F((-1) ** j * paths(shape, (n - j,) if j < n else ()), factorial(j))
            for j in range(n + 1)
        )
        val = len(group) * b / dim
        assert val.denominator == 1
        eigs[int(val)] += dim * dim

    # The identity column of a central convolution determines the whole matrix.
    M = {
        s: Counter(cycle_type(tuple(p[i] for i in h)) for h in deranged)
        for s, p in reps.items()
    }
    eye = (1,) * n
    col = annihilator = {s: int(s == eye) for s in reps}
    for h, eigen in enumerate(eigs):
        assert len(group) * col[eye] == sum(m * v**h for v, m in eigs.items())
        col = {s: sum(amt * col[t] for t, amt in row.items()) for s, row in M.items()}
        annihilator = {
            s: sum(amt * annihilator[t] for t, amt in row.items())
            - eigen * annihilator[s]
            for s, row in M.items()
        }
    assert not any(annihilator.values())
    return len(group)


if __name__ == "__main__":
    mask_audit()
    print("higher-nullity rational comparisons:", nullity_thresholds())
    print(
        "finite Walsh coefficients:",
        sum(
            alternating_masks(t, m, frozenset(T))
            for t, m, T in [(3, 2, [0, 1, 2]), (3, 2, [1, 2, 3]), (2, 3, [0, 1, 2, 4])]
        ),
    )
    print(
        "odd symmetric coefficients:",
        sum(odd_symmetric(t, q) for t, q in [(2, 3), (3, 3), (2, 5), (2, 7)]),
    )
    print(
        "measured odd symmetric coefficients:",
        sum(symmetric_measurements(q, m) for q, m in [(3, 1), (3, 2), (5, 1)]),
    )
    print("symmetric/alternating rational series coefficients:", symmetric_identity())
    print(
        "Hermitian coefficients:",
        sum(
            hermitian_finite(q, m) for q, m in [(2, 0), (2, 1), (2, 2), (3, 0), (3, 1)]
        ),
    )
    print("Hermitian nonwinning rational exclusions:", hermitian_thresholds())
    print(
        "permutation eigenvalues with multiplicity:",
        sum(permutation_spectrum(n) for n in range(2, 7)),
    )
