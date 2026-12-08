"""Exact push-forward Fourier certificates for the carry restrictions."""

from fractions import Fraction
from collections import Counter
from itertools import combinations, product
from math import comb, factorial, isqrt, lgamma, log, prod
from random import Random


def walsh(values):
    values = list(values)
    step = 1
    while step < len(values):
        for i in range(0, len(values), step * 2):
            for j in range(i, i + step):
                a, b = values[j], values[j + step]
                values[j], values[j + step] = a + b, a - b
        step *= 2
    return values


def linear(basis, x):
    v = 0
    while x:
        bit = x & -x
        v ^= basis[bit.bit_length() - 1]
        x ^= bit
    return v


def audit(bits, m, h, seed):
    q = 1 << bits
    count = comb(m, h) * (q - 1) ** h
    p = 1 << (count - 1).bit_length()
    ell = p.bit_length() - 1
    rng = Random(seed)
    weight_h = []
    for positions in combinations(range(m), h):
        for symbols in product(range(1, q), repeat=h):
            weight_h.append(sum(v << (i * bits) for i, v in zip(positions, symbols)))
    maps = 0
    while True:
        maps += 1
        ht = [rng.randrange(p) for _ in range(m * bits)]
        rep = {}
        for z in weight_h:
            rep.setdefault(linear(ht, z), z)
        if 2 * len(rep) >= count:
            break
    image = [
        sum(((ht[i] & x).bit_count() % 2) << i for i in range(m * bits))
        for x in range(p)
    ]

    # Duplicated logical endpoints, if present, have no effect on either norm.
    def nonzero_letters(x):
        return all((x >> (i * bits)) & (q - 1) for i in range(m))

    freq = walsh([int(nonzero_letters(x)) for x in range(q**m)])
    local = Fraction((-1) ** h * (q - 1) ** (m - h), q**m)
    assert all(Fraction(freq[z], q**m) == local for z in rep.values())
    total = 0
    best = 0
    for offset in range(q**m):
        folded = walsh([int(nonzero_letters(v ^ offset)) for v in image])
        cert = sum(
            (-1) ** (h + ((offset & z).bit_count() % 2)) * folded[y]
            for y, z in rep.items()
        )
        norm = sum(map(abs, folded))
        assert cert <= norm
        total += cert
        best = max(best, norm)
    assert Fraction(total, p * q**m) == len(rep) * abs(local)
    # Literal three-bit letters for all q equality-forbidding comparisons.
    for x in range(q):
        for y in range(q):
            left = right = 0
            for symbol in range(q):
                l = 0 if x == symbol else 1
                r = 0 if y == symbol else 2
                left |= (l << 1) << (3 * symbol)
                right |= ((r << 1) | 1) << (3 * symbol)
            zeros = (left ^ right) ^ ((1 << (3 * q)) - 1)
            assert (not (zeros & (zeros >> 1))) == (x != y)
    print(
        "Fourier",
        q,
        m,
        h,
        p,
        len(rep),
        q**m,
        len(image),
        "mean dual",
        len(rep) * abs(local),
        "best norm",
        Fraction(best, p),
    )


def matrix_rank(matrix, dim):
    pivots = [0] * dim
    mask = (1 << dim) - 1
    for row_index in range(dim):
        row = (matrix >> (dim * row_index)) & mask
        while row:
            pivot = row.bit_length() - 1
            if not pivots[pivot]:
                pivots[pivot] = row
                break
            row ^= pivots[pivot]
    return sum(bool(row) for row in pivots)


def matrix_layers(dim):
    P = [Fraction(1)]
    for i in range(1, dim + 1):
        P.append(P[-1] * (1 - Fraction(1, 1 << i)))
    for k in range(dim + 1):
        count = (1 << ((2 * dim - k) * k)) * (P[dim] / P[dim - k]) ** 2 / P[k]
        power = dim * k - k * (k - 1) // 2
        coefficient = (-1) ** k * P[dim - k] / (1 << power)
        assert count.denominator == 1
        assert count * coefficient**2 == P[dim]**2 / (P[k] * (1 << k))
        yield count.numerator, coefficient


def nonsingularity(dim):
    radix = 1 << dim
    n = 1 << (dim * dim)
    ranks = [matrix_rank(x, dim) for x in range(n)]
    values = [int(k == dim) for k in ranks]
    if dim <= 3:
        for matrix, accepted in enumerate(values):
            rows = [(matrix >> (dim * i)) & (radix - 1) for i in range(dim)]
            # Compare the zero matrix against every matrix in the physical word encoding.
            left = right = 0
            start = 0
            for v in range(1, radix):
                image = sum(((r & v).bit_count() % 2) << i for i, r in enumerate(rows))
                for symbol in range(radix):
                    left |= (0 if symbol == 0 else 2) << start
                    right |= (1 if symbol == image else 5) << start
                    start += 3
            equal_bits = (left ^ right) ^ ((1 << start) - 1)
            assert accepted == (not (equal_bits & (equal_bits >> 1)))
    counts = Counter(ranks)
    spectrum = walsh(values)
    for k, (count, coefficient) in enumerate(matrix_layers(dim)):
        assert count == counts[k]
        assert coefficient * n == int(coefficient * n)
        raw = int(coefficient * n)
        assert all(value == raw for value, rank in zip(spectrum, ranks) if rank == k)
    print("matrix spectra", dim, n, sorted(counts.items()))


def product_interval(x):
    factors = 45
    upper = prod(1 - x / (1 << i) for i in range(factors))
    return upper * (1 - x / (1 << (factors - 1))), upper


def log_interval(x):
    z = (x - 1) / (x + 1)
    terms = 24
    lower = 2 * sum(z**i / i for i in range(1, 2 * terms, 2))
    i = 2 * terms + 1
    return lower, lower + 2 * z**i / (i * (1 - z * z))


def types_certificate():
    dim, j = 16, 35
    multiplicities = (10, 18, 21, 21, 18, 15, 11, 8, 6)
    joint_count = factorial(sum(multiplicities)) // prod(factorial(m) for m in multiplicities)
    amplitude = Fraction(1)
    for (count, coefficient), m in zip(matrix_layers(dim), multiplicities):
        joint_count *= count**m
        amplitude *= abs(coefficient)**m
    numerator = joint_count ** (j + 1) * amplitude.numerator ** (2 * j)
    assert numerator > (16 * amplitude.denominator) ** (2 * j)
    print("multi-rank certificate", dim, j, sum(multiplicities), joint_count.bit_length())

    xlo, xhi = (Fraction(x, 1 << 30) for x in (847651461, 847651462))
    Plo, Phi = product_interval(Fraction(1, 2))
    assert product_interval(xlo)[0] > Phi**2
    assert product_interval(xhi)[1] < Plo**2
    lo2, hi2 = log_interval(Fraction(2))
    clo = lo2 / log_interval(2 * xhi)[1]
    chi = hi2 / log_interval(2 * xlo)[0]
    assert Fraction(151769034, 10**8) < clo < chi < Fraction(151769035, 10**8)
    print("critical constant", f"{float(clo):.11f}", f"{float(chi):.11f}")


if __name__ == "__main__":
    for example in [(2, 3, 1, 71), (2, 4, 2, 72), (3, 3, 2, 94), (2, 5, 3, 95)]:
        audit(*example)
    for h in (2, 4, 8, 16, 32, 64, 128, 256):
        loss = 1.5 + (h / 2 - h / 2 * log(h / 2) + lgamma(h + 1) / 2) / log(2)
        print("layer", h, "sufficient limiting c <", f"{h / (2 * loss):.8f}")
    for dim in range(1, 5):
        nonsingularity(dim)
    for j in range(2, 4097):
        k = 1 + isqrt(9 * j + 3)
        dim = (j + 1) // 2 + k
        assert (2 * dim - k) * k - 4 >= j * (k + 9)
    print("uniform overlap parameter checks", 4095)
    types_certificate()
