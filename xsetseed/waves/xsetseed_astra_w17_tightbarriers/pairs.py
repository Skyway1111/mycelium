"""Width-15 contradiction from complementary coordinate pairs and the positive Walsh proxy."""
from fractions import Fraction
from pathlib import Path
import numpy as np

from memberships import threshold
from signed import SCALE, carry, walsh


def separation_colors(codegrees, group_size):
    # Every translated separating set is a clique in this graph, including zero.
    compatible = codegrees >= group_size - 2 * 63
    labels = np.flatnonzero(compatible)
    graph = compatible[labels[:, None] ^ labels]
    np.fill_diagonal(graph, False)
    order = np.argsort(-graph.sum(axis=1), kind="stable")
    graph = graph[order][:, order]
    adjacency = [int.from_bytes(np.packbits(row, bitorder="little").tobytes(), "little") for row in graph]
    colors = []
    unused = (1 << len(labels)) - 1
    while unused:
        available = unused
        color = 0
        while available:
            bit = available & -available
            color |= bit
            unused ^= bit
            available &= ~(bit | adjacency[bit.bit_length() - 1])
        colors.append(color)
    # Check the certificate against the original carry intersections.
    checked = set()
    for color in colors:
        group = [int(labels[order[i]]) for i in range(len(labels)) if color >> i & 1]
        assert not checked.intersection(group)
        assert all(codegrees[a ^ b] < group_size - 126 for i, a in enumerate(group) for b in group[:i])
        checked.update(group)
    assert checked == set(labels.tolist())
    return len(colors), len(labels)


def pair_cap(width):
    ok, f = carry(width)
    degree = int(ok.sum())
    n = len(ok)
    auto = walsh(f * f) // n
    direct = np.zeros(n, dtype=np.int64)
    labels = np.arange(n)
    for displacement in np.flatnonzero(ok):
        direct += ok[labels ^ displacement]
    assert np.array_equal(auto, direct)
    if width in (14, 15):
        even_mask = sum(1 << i for i in range(0, width - 1, 2))
        subspace = labels[(labels & ~even_mask) == 0]
        assert len(subspace) == 128 and min(auto[subspace]) >= 128
    steps = [degree - int(auto[1 << i]) for i in range(width - 1)]
    cap = min(degree + 63, 4 * 63 + 63 + max(steps))
    assert (cap + 1) * degree < (cap + 1 - 63) * n
    return cap, auto, steps


def verify():
    width = 15
    ok, _ = carry(width)
    n = len(ok)
    threshold_size = 255
    cap, auto, steps = pair_cap(width)
    exceptions, graph_order = separation_colors(auto, threshold_size)
    assert (cap, max(steps), exceptions, graph_order) == (836, 521, 106, 1203)
    assert 19 + 2 * exceptions < threshold_size
    small = threshold_size - 1
    nonheavy_mass = 12 * Fraction(small * cap, small + cap)
    false_mass = nonheavy_mass + 2 * 123 + Fraction(3 * 13, 4)
    with np.load(Path(__file__).with_name("signed_witness.npz")) as data:
        z = data["pos15"].astype(np.int64)
        assert max(abs(z)) == SCALE
        h = walsh(z)
        loss = int(np.maximum(-h, 0).max())
        true_floor = int(h[ok].sum()) - 3 * int(np.maximum(-h[ok], 0).sum())
        gap = true_floor - 4 * n * SCALE
        assert (n, loss, gap) == (16384, 1017246, 2695401000)
        slack = gap - loss * false_mass
        per_pair = (threshold_size - exceptions) * SCALE - Fraction(loss * exceptions**2, n)
        assert slack > 0 and per_pair > 0
        assert gap > loss * (nonheavy_mass + 2 * 149 + 3 * 4)
        from width9 import walsh as integer_walsh
        assert np.array_equal(h, integer_walsh(z.tolist()))
        print("width 15 impossible: group cap, graph order, colors:", cap, graph_order, exceptions)
        print("nonheavy two-term and total false mean bounds:", nonheavy_mass, false_mass)
        print("strict dual slack and gain per rotated pair:", slack, per_pair)
        for r, three, balanced, upper, cutoff, expected in (
            (13, 121, 26, 191, 16, (48, 385)),
            (14, 124, 92, 255, 64, (38, 284)),
        ):
            cap, auto, _ = pair_cap(r)
            exception, order = separation_colors(auto, upper)
            assert (exception, order) == expected and 19 + 2 * exception < upper
            zr = data["pos" + str(r)].astype(np.int64)
            allowed, _ = carry(r)
            hr = walsh(zr)
            negative = int(np.maximum(-hr, 0).max())
            norm = int(np.abs(zr).max())
            raw = int(hr[allowed].sum()) - 3 * int(np.maximum(-hr[allowed], 0).sum()) - 4 * len(zr) * norm
            assert (upper - exception) * norm * len(zr) > negative * exception**2
            other = 2 * three + Fraction(39, 4)
            need = threshold(r, zr) - other
            side = need * cap / (12 * cap - need)
            assert (side.numerator + side.denominator - 1) // side.denominator == balanced
            medium = Fraction(raw, negative) - other - 12 * Fraction(cutoff * cap, cutoff + cap)
            assert medium > (Fraction(9921, 100) if r == 13 else Fraction(25757, 100))
            print("width, required smaller-side interval, cap, colors:", r, (balanced, upper - 1), cap, exception)
            print("two-term zeros per row with smaller side in", (cutoff + 1, upper - 1), "at least", medium)



if __name__ == "__main__":
    verify()
