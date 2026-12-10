"""Minimum number of contained affine binary comparisons covering a carry row."""

from functools import cache


def optimum(bits):
    allowed = [x for x in range(1 << bits) if not x & (x >> 1)]
    universe = (1 << len(allowed)) - 1
    candidates = {universe}
    for j in range(bits - 1):
        cuts = [
            sum(1 << i for i, x in enumerate(allowed) if ((x >> j) & 3) != f)
            for f in (0, 1, 2)
        ]
        candidates = {s & t for s in candidates for t in cuts}
    maxi = []
    for s in sorted(candidates, key=lambda x: (-x.bit_count(), x)):
        if not any(s & t == s for t in maxi):
            maxi.append(s)
    choices = [[s for s in maxi if s >> i & 1] for i in range(len(allowed))]

    @cache
    def cover(rest, d):
        if not rest:
            return ()
        if d == 0:
            return None
        if rest.bit_count() > d * max((s & rest).bit_count() for s in maxi):
            return None
        i = min(
            (i for i in range(len(allowed)) if rest >> i & 1),
            key=lambda i: len(choices[i]),
        )
        for s in sorted(choices[i], key=lambda s: -(s & rest).bit_count()):
            extension = cover(rest & ~s, d - 1)
            if extension is not None:
                return (s,) + extension
        return None

    for k in range(1, len(maxi) + 1):
        witness = cover(universe, k)
        if witness is not None:
            assert all(any(s >> i & 1 for s in witness) for i in range(len(allowed)))
            print(
                "width, edges per row, maximal affine spaces, optimum, search states",
                bits + 1,
                len(allowed),
                len(maxi),
                k,
                cover.cache_info().currsize,
            )
            return k


if __name__ == "__main__":
    assert optimum(7) == 5
    assert optimum(8) == 7
