"""Alternating forms with extra linear measurements. All certificates are rational."""

from fractions import Fraction as F
from functools import cache
from itertools import combinations
from math import comb, log2, prod


def gauss(n, k, q=2):
    if not 0 <= k <= n:
        return 0
    return prod(q**n - q**i for i in range(k)) // prod(q**k - q**i for i in range(k))


def multiply(a, b):
    out = [F(0)] * (len(a) + len(b) - 1)
    for i, v in enumerate(a):
        for j, w in enumerate(b):
            out[i + j] += v * w
    return out


@cache
def mass(m, parity, q):
    """Limit acceptance probability divided by the odd Euler product."""
    if m == 0:
        return F(1 - parity)
    return prod(1 + F(1, q**i) for i in range(1, m))


@cache
def polynomial(m, parity, q):
    """Signed normalized coefficient / O, as a polynomial in q**(-k)."""
    out = [F(0)] * (m + 1)
    basis, weight = [F(1)], F(1)
    for h in range(m + 1):
        factor = weight * mass(m - h, (parity - h) % 2, q)
        for i, b in enumerate(basis):
            out[i] += b * factor
        basis = multiply(basis, [1, -(q**h)])
        weight *= -(1 - F(q**h, q**m)) * F(1, q**h) / (1 - F(1, q ** (h + 1)))
    return tuple(out)


def pref(y, q, terms=30):
    step = q * q
    value = prod(1 - y / step**i for i in range(terms))
    return value * (1 - F(step, step - 1) * y / step**terms), value


def lift(m, d, q):
    return gauss(m, d, q) * F(q) ** ((3 * d * d - d) // 2 - 2 * m * d)


@cache
def expansion(m, parity, q):
    out = []
    for d in range(m + 1):
        coef = polynomial(m - d, (parity - d) % 2, q)
        out.append((d, lift(m, d, q), multiply(coef, coef)))
    return out


def interval(m, x, parity=0, q=2):
    # Only two infinite products occur, regardless of m.
    y = [x / q, x / q**2]
    amplitudes = [F(0), F(0)]
    for d, factor, pol in expansion(m, parity, q):
        partial = [F(1), F(1)]
        for i, v in enumerate(pol):
            j = i % 2
            amplitudes[j] += v * partial[j] * factor * x**d
            partial[j] *= 1 - y[j] / q ** (2 * (i // 2))
    low = high = F(0)
    for coeff, arg in zip(amplitudes, y):
        a, b = pref(arg, q)
        bounds = [coeff / a, coeff / b]
        low += min(bounds)
        high += max(bounds)
    a, b = pref(F(1, q), q)
    assert low > 0
    return low * a * a, high * b * b


@cache
def finite_mean(m, t, q=2):
    if not t:
        return F(1)
    # Rogers-Szego recurrence, equivalently the subspace Mobius sum.
    y = F(-1, q**m)
    if t == 1:
        return 1 + y
    return (1 + y) * finite_mean(m, t - 1, q) - y * (1 - F(1, q ** (t - 1))) * finite_mean(
        m, t - 2, q
    )


@cache
def normalized(m, t, k, q=2):
    if k == 0:
        return finite_mean(m, t, q)
    value = normalized(m, t - 2, k - 1, q)
    if m:
        value -= F(1, q ** (k - 1)) * (1 - F(1, q**m)) * normalized(m - 1, t - 1, k - 1, q)
    return value


def coefficient(m, t, d, k, q=2):
    h = d * (2 * t - d - 1) // 2
    return (
        (-1) ** (k + d)
        * F(q) ** (comb(d, 2) - m * d - h - (t - d) * k + k * k)
        * normalized(m - d, t - d, k, q)
    )


def population(m, t, d, k, q=2):
    h = d * (2 * t - d - 1) // 2
    altern = F(q) ** comb(2 * k, 2) * prod(
        1 - F(1, q ** (2 * i - 1)) for i in range(1, k + 1)
    )
    return (
        gauss(m, d, q)
        * prod(q**t - q**i for i in range(d))
        * q**h
        * gauss(t - d, 2 * k, q)
        * altern
    )


def basis(rows):
    piv = {}
    for v in rows:
        while v and v.bit_length() in piv:
            v ^= piv[v.bit_length()]
        if v:
            piv[v.bit_length()] = v
    return tuple(piv.values())


def brute(m, t):
    import numpy as np

    pairs = list(combinations(range(t), 2))
    nalt = 1 << len(pairs)
    forms = []
    for b in range(nalt):
        mat = [0] * t
        for i, (x, y) in enumerate(pairs):
            if b >> i & 1:
                mat[x] ^= 1 << y
                mat[y] ^= 1 << x
        forms.append(mat)
    size = nalt << (m * t)
    values = np.empty(size, dtype=np.int64)
    labels = np.empty(size, dtype=np.int64)
    classes = {}
    for a in range(1 << (m * t)):
        rows = [(a >> (i * t)) % (1 << t) for i in range(m)]
        sub = tuple(
            v for v in range(1 << t) if all((v & w).bit_count() % 2 == 0 for w in rows)
        )
        if sub not in classes:
            dual = basis(sub)
            d = t - len(dual)
            ranks = []
            for mat in forms:
                bil = []
                for u in dual:
                    bu = sum(((u & w).bit_count() % 2) << i for i, w in enumerate(mat))
                    bil.append(
                        sum(((bu & v).bit_count() % 2) << j for j, v in enumerate(dual))
                    )
                ranks.append(10 * d + len(basis(bil)) // 2)
            classes[sub] = ranks
        start = a * nalt
        labels[start : start + nalt] = classes[sub]
        values[start : start + nalt] = [len(basis([*mat, *rows])) == t for mat in forms]
    for i in range(size.bit_length() - 1):
        v = values.reshape(-1, 2, 1 << i)
        lo = v[:, 0].copy()
        v[:, 0], v[:, 1] = lo + v[:, 1], lo - v[:, 1]
    for key in np.unique(labels):
        d, k = divmod(int(key), 10)
        sel = values[labels == key]
        a = size * coefficient(m, t, d, k)
        assert a.denominator == 1 and np.all(sel == a.numerator)
        assert len(sel) == population(m, t, d, k)
    return size


def field_ops(q):
    field = range(q)
    if q == 4:
        add = [[a ^ b for b in field] for a in field]
        mul = [[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]]
        trace, char = [0, 0, 1, 1], 2
    else:
        add = [[(a + b) % q for b in field] for a in field]
        mul = [[a * b % q for b in field] for a in field]
        trace, char = list(field), q
    neg = [row.index(0) for row in add]
    return add, mul, neg, trace, char


def field_rank(add, mul, neg):
    def rank(rows):
        pivots = {}
        for row in rows:
            for i in range(len(row)):
                val = row[i]
                if not val:
                    continue
                if i not in pivots:
                    pivots[i] = row
                    break
                old = pivots[i]
                row = [add[mul[old[i]][v]][neg[mul[val][w]]] for v, w in zip(row, old)]
        return len(pivots)
    return rank


def brute_field(q, m, t):
    """Check each trace-character coefficient using integer character counts."""
    from collections import Counter
    from itertools import product

    add, mul, neg, _, _ = field_ops(q)
    rank = field_rank(add, mul, neg)
    pairs = list(combinations(range(t), 2))
    words = list(product(range(q), repeat=len(pairs) + m * t))
    value = []
    classes = []
    for word in words:
        mat = [[0] * t for _ in range(t)]
        for (i, j), v in zip(pairs, word):
            mat[i][j], mat[j][i] = v, neg[v]
        rows = [list(word[start : start + t]) for start in range(len(pairs), len(word), t)]
        value.append(rank(mat + rows) == t)
        d = rank(rows)
        bordered = [r + [a[i] for a in rows] for i, r in enumerate(mat)]
        bordered += [[neg[v] for v in a] + [0] * m for a in rows]
        quotient_rank = rank(bordered) - 2 * d
        assert quotient_rank >= 0 and quotient_rank % 2 == 0
        classes.append((d, quotient_rank // 2))
    for (d, k), count in Counter(classes).items():
        assert count == population(m, t, d, k, q)
    coeffs = {c: coefficient(m, t, *c, q) for c in set(classes)}
    return character_counts(q, words, value, [coeffs[c] for c in classes])


def character_counts(q, words, value, predictions):
    import numpy as np

    _, mul, _, trace, char = field_ops(q)
    table = np.array(trace, dtype=np.int16)[np.array(mul)]
    domain = np.array(words)
    support = domain[value]
    size = len(words)
    for start in range(0, size, 48):
        frequencies = domain[start : start + 48]
        phase = np.zeros((len(frequencies), len(support)), dtype=np.int16)
        for i in range(domain.shape[1]):
            phase += table[frequencies[:, i, None], support[:, i]]
        phase %= char
        count = np.count_nonzero(phase == 1, axis=1)
        for s in range(2, char):
            assert np.array_equal(count, np.count_nonzero(phase == s, axis=1))
        transform = np.count_nonzero(phase == 0, axis=1) - count
        for expected, result in zip(predictions[start:], transform):
            assert int(result) == size * expected
    return size


def rectangular_check(q, m, t):
    from collections import Counter
    from itertools import product

    s = t + m
    add, mul, neg, _, _ = field_ops(q)
    rank = field_rank(add, mul, neg)
    words = list(product(range(q), repeat=s * t))
    ranks = [rank([w[i : i + t] for i in range(0, len(w), t)]) for w in words]
    coeffs = {}
    for d, count in Counter(ranks).items():
        assert count == gauss(t, d, q) * prod(q**s - q**i for i in range(d))
        coeffs[d] = ((-1)**d * F(q)**(comb(d, 2) - s*d)
                     * prod(1 - F(1, q**i) for i in range(m + 1, s - d + 1)))
    return character_counts(q, words, [d == t for d in ranks], [coeffs[d] for d in ranks])


def symmetric_check(q, m, t):
    """Compare the actual symmetric kernel and quadratic frequency blocks in characteristic two."""
    import numpy as np

    add, mul, neg, trace, char = field_ops(q)
    assert char == 2
    rank = field_rank(add, mul, neg)
    pairs = list(combinations(range(t), 2))
    off_count, diag_count = q ** len(pairs), q**t

    def digits(word, length):
        return [(word // q**i) % q for i in range(length)]

    def matrix(off):
        mat = [[0] * t for _ in range(t)]
        for (i, j), v in zip(pairs, off):
            mat[i][j] = mat[j][i] = v
        return mat

    def walsh(a):
        out = a.copy()
        for i in range(out.size.bit_length() - 1):
            v = out.reshape(-1, 2, 1 << i)
            lo = v[:, 0].copy()
            v[:, 0], v[:, 1] = lo + v[:, 1], lo - v[:, 1]
        return out

    forms = [matrix(digits(b, len(pairs))) for b in range(off_count)]
    diagonals = [digits(d, t) for d in range(diag_count)]
    shift = np.array([sum(mul[d[i]][d[j]] * q**k for k, (i, j) in enumerate(pairs))
                      for d in diagonals])
    shape = (q ** (m * t), diag_count, off_count)
    alt = np.zeros(shape, dtype=np.int64)
    sym = np.zeros_like(alt)
    for a in range(shape[0]):
        rows = [digits(a // q**(i * t), t) for i in range(m)]
        for di, d in enumerate(diagonals):
            for b, mat in enumerate(forms):
                alt[a, di, b] = rank([*mat, d, *rows]) == t
                full = [row.copy() for row in mat]
                for i, v in enumerate(d):
                    full[i][i] = mul[v][v]
                sym[a, di, b] = rank(full + rows) == t
            assert np.array_equal(sym[a, di], alt[a, di, np.arange(off_count) ^ shift[di]])
    binary_dual = [next(v for v in range(q)
                        if all(trace[mul[v][x]] == ((w & x).bit_count() % 2) for x in range(q)))
                   for w in range(q)]
    for w in range(off_count):
        polar = matrix([binary_dual[v] for v in digits(w, len(pairs))])
        twice_s = rank(polar)
        chirp = np.array([(-1) ** ((w & int(h)).bit_count() % 2) for h in shift])
        kernel = abs(walsh(chirp))
        assert np.count_nonzero(kernel) == q**twice_s
        assert np.all(kernel[kernel != 0] == q**(t - twice_s // 2))
    fa, fs = walsh(alt), walsh(sym)
    assert np.array_equal((fa**2).sum(axis=1), (fs**2).sum(axis=1))
    return sym.size


def ln_bounds(x):
    z = (x - 1) / (x + 1)
    s = 2 * sum(z ** (2 * i + 1) / (2 * i + 1) for i in range(27))
    return s, s + 2 * z**55 / (55 * (1 - z * z))


def rounding(m, q=2):
    lo, hi = F(1), F(2)
    for _ in range(37):
        x = (lo + hi) / 2
        a, b = interval(m, x, q=q)
        if b < 1:
            lo = x
        else:
            assert a > 1
            hi = x
    l, u = ln_bounds(F(2))
    c_lo, c_hi = l / ln_bounds(hi)[1], u / ln_bounds(lo)[0]
    scale = 10**8
    bot = (c_lo * scale).__floor__()
    top = (c_hi * scale).__ceil__()
    assert top - bot <= 2
    return f"({bot / scale:.8f}, {top / scale:.8f})"


def joint_check(m, t, j, q=2):
    low = high = F(0)
    scale = 1 << 48
    for d in range(min(m, t) + 1):
        for k in range((t - d) // 2 + 1):
            a = abs(coefficient(m, t, d, k, q))
            if not a:
                continue
            mass = population(m, t, d, k, q) * a * a
            trial = int(
                scale * 2 ** (2 * (log2(a.denominator) - log2(a.numerator)) / (j + 1))
            )

            left_factor = a.numerator**2
            right = scale ** (j + 1) * a.denominator**2
            while trial ** (j + 1) * left_factor > right:
                trial -= 1
            while (trial + 1) ** (j + 1) * left_factor <= right:
                trial += 1
            low += mass * trial / scale
            high += mass * (trial + 1) / scale
    print("finite tilt minus one, q,m,t,j", q, m, t, j, float(low - 1), float(high - 1))
    return low, high


def main():
    cases = [(t, m) for t in (2, 3, 4) for m in range(6) if comb(t, 2) + t * m <= 17]
    print(
        "Walsh coefficients:",
        sum(brute(m, t) for t, m in cases),
        "in",
        len(cases),
        "domains",
    )
    for m in range(11):
        print("m", m, "critical c", rounding(m))
    for m in range(3, 16):
        for p in (0, 1):
            assert interval(m, F(3, 2), p)[1] < 1
    print("26 exact exclusions at x=3/2 for m=3..15, both parities")
    assert joint_check(12, 4, 36)[1] < 1 and joint_check(20, 4, 36)[0] > 1
    field_cases = [
        (3, 2, 2), (3, 1, 3), (3, 0, 4), (4, 2, 2), (4, 1, 3), (5, 1, 2)
    ]
    total = sum(brute_field(*case) for case in field_cases)
    print("prime and extension-field coefficients", total, "in", len(field_cases), "domains")
    checks = 0
    for q in range(3, 41):
        m = 3
        while q ** (m - 1) <= 1600:
            for parity in (0, 1):
                assert interval(m, F(3, 2), parity, q)[1] < 1
                checks += 1
            m += 1
    print("larger-field rational exclusions", checks)
    for q in (3, 4, 5):
        print("field size", q, "two-measurement interval", rounding(2, q))
    for m, t in [(0, 4), (1, 3), (2, 2)]:
        assert joint_check(m, t, 28, 64)[0] > 1 and joint_check(m, t, 44, 64)[1] < 1
    cases = [(2, 1, 4), (2, 2, 3), (4, 0, 3), (4, 1, 2)]
    print("symmetric field inputs and coefficients", sum(symmetric_check(*c) for c in cases))
    cases = [(2, 1, 3), (3, 1, 2), (4, 0, 2), (5, 0, 2)]
    print("general rectangular coefficients", sum(rectangular_check(*c) for c in cases))


if __name__ == "__main__":
    main()
