"""Certify stabilizers of every union at a possible polygon diagonal."""
from itertools import combinations


def rank_certificate(r):
    width = r - 1
    n = 1 << width
    allowed = [i for i in range(n) if not ((z := n-1-i) & (z >> 1))]
    support = sum(1 << i for i in allowed)
    # Coordinate planes, then parity masks of low degrees.
    full = (1 << n) - 1
    planes = [full // ((1 << (1 << j)) + 1) << (1 << j) for j in range(width)]
    tests = []
    def extend(degree):
        for subset in combinations(range(width), degree):
            idx, mask = 0, 0
            for j in subset:
                idx |= 1 << j
                mask ^= planes[j]
            tests.append((idx, mask))
    extend(1)
    extend(2)
    max_tests = 0
    max_degree = 2
    for delta in allowed:
        translated = support
        for j, plane in enumerate(planes):
            if delta >> j & 1:
                k = 1 << j
                translated = ((translated & plane) >> k) | ((translated & ~plane) << k)
        union = support | translated
        size = union.bit_count()
        basis = {}
        k = 0
        while len(basis) < width-1:
            if k == len(tests):
                max_degree += 1
                assert max_degree <= width
                extend(max_degree)
            idx, mask = tests[k]
            k += 1
            if (idx & delta).bit_count() % 2 or 2*(union & mask).bit_count() == size:
                continue
            while idx and (pivot := idx.bit_length()) in basis:
                idx ^= basis[pivot]
            if idx:
                basis[idx.bit_length()] = idx
        max_tests = max(max_tests, k)
    return r, len(allowed), max_degree, max_tests


if __name__ == "__main__":
    for r in range(9, 17):
        print(*rank_certificate(r))
