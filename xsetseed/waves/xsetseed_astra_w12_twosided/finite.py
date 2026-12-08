"""Integer moment and Walsh certificates for three-term leaks and finite noisy carry."""

from pathlib import Path
import importlib.util
import sys
import numpy as np

WAVES = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WAVES / "xsetseed_astra_w10_frontier"))
from sparse_four import carry, walsh, smallest_indices

spec = importlib.util.spec_from_file_location(
    "w11finite", WAVES / "xsetseed_astra_w11_highoverlap" / "finite.py"
)
prev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prev)


def caps(r):
    ok, sp = carry(r)
    n = len(ok)
    d = int(ok.sum())
    yz = walsh(sp * sp) // n
    totals = np.cumsum(np.sort(yz)[::-1], dtype=np.int64)
    idx = np.arange(n)
    table = {}

    def cached(t, z):
        if t not in table:
            w = ok ^ ok[idx ^ t]
            conv = walsh(walsh(w.astype(np.int64)) * sp) // n
            # Only small initial segments are needed.
            top = np.partition(conv, len(conv) - 1400)[-1400:]
            table[t] = np.cumsum(np.sort(top)[::-1], dtype=np.int64)
        return int(table[t][z - 1])

    def legal(z, last, edits):
        b = z - last + 1
        if b <= edits or (z * d - 4 * n) * b <= z * int(totals[z - 1]):
            return False
        shifts = np.flatnonzero(2 * (d - yz) * (b - edits) <= 2 * int(totals[z - 1]))
        for delta in shifts:
            if delta and delta <= int(f"{delta:0{r - 1}b}"[::-1], 2):
                if 2 * (d - int(yz[delta])) * (b - edits) <= cached(int(delta), z):
                    return False
        return True

    last = 1
    bounds = []
    for e in (3, 6, 12):
        for z in range(last, 1400):
            if legal(z, last, e):
                break
        else:
            raise AssertionError("no cap")
        bounds.append(z)
        last = z
    return bounds, len(table)


def dyadic_exception(max_special, steps=550):
    # At a genuine three-term zero, only (+t,+t,-2t) has proxy weight three.
    ok, sp = carry(16)
    n = len(ok)
    bad = np.flatnonzero(~ok)
    z = np.clip(sp / 16, -1, 1)
    mom = np.zeros(n)
    sq = np.ones(n)
    result = 0
    for it in range(steps + 1):
        h = walsh(np.rint(z * 4096).astype(np.int64))
        neg = np.maximum(-h, 0)
        worst = bad[smallest_indices(h[bad], 423)]
        special = bad[smallest_indices(h[bad], max_special + 4)]
        four = bad[smallest_indices(h[bad], 4)]
        value = int(
            h[ok].sum()
            - 9 * neg[ok].sum()
            - 2 * neg[worst].sum()
            - neg[special].sum()
            - 3 * neg[four].sum()
        )
        result = max(result, value)
        grad = ok.astype(np.int32)
        grad[ok & (h < 0)] += 9
        for ids, amount in ((worst, 2), (special, 1), (four, 3)):
            grad[ids[h[ids] < 0]] += amount
        g = walsh(grad).astype(float)
        mom = 0.85 * mom + 0.15 * g
        sq = 0.98 * sq + 0.02 * g * g
        z = np.clip(z + 0.08 / (1 + it / 160) * mom / np.sqrt(sq + 1e-12), -1, 1)
    print("mandatory (+t,+t,-2t)", max_special, result, 10 * n * 4096, flush=True)
    return result > 10 * n * 4096


def affine_rows():
    from random import Random

    rng = Random(524)
    trials = 0
    for widths in ((4, 4, 4, 4), (5, 5, 5, 4, 4)):
        limit = 1 + sum((1 << width) - 1 for width in widths)
        for _ in range(64):
            row = np.zeros(1 << 9, dtype=np.int64)
            for width in widths:
                forms = [
                    (rng.randrange(1, len(row)), rng.randrange(2)) for _ in range(width)
                ]
                weight = rng.choice((-3, -2, -1, 1, 2, 3))
                row += weight * np.fromiter(
                    (
                        all((x & a).bit_count() % 2 == b for a, b in forms)
                        for x in range(len(row))
                    ),
                    dtype=np.int64,
                )
            freq = np.count_nonzero(walsh(row))
            assert freq <= limit
            assert not freq or freq * np.count_nonzero(row) >= len(row)
            trials += 1
    print("signed affine rows", trials)


def noise():
    for r in range(22, 29):
        f, g = 0, 1
        for _ in range(r + 1):
            f, g = g, f + g
        for s, profile in ((4, [4] * 4), (5, [5, 5, 5, 4, 4])):
            support = 1 + sum((1 << h) - 1 for h in profile)
            assert support <= s**3
            print(
                "noise",
                r,
                s,
                "additional budget",
                2 ** (r - 1) // s**3 - f,
                "Fourier limit",
                support,
            )


def noisy_walsh(r, load, false, iterations, initial, step, decay, expected):
    # The ceiling of the mean false budget safely covers both parity components together.
    ok, spectrum = carry(r)
    n = len(ok)
    bad = np.flatnonzero(~ok)
    scale = 4096
    proxy = load * (load + 1) // 2
    zero = load * (load - 1) // 2
    z = np.clip(spectrum * initial, -scale, scale)
    del spectrum
    for it in range(iterations + 1):
        h = walsh(z)
        if it == iterations:
            break
        ids = bad[smallest_indices(h[bad], false)]
        gradient = ok.astype(np.int32)
        gradient[ok & (h < 0)] += proxy - 1
        gradient[ids[h[ids] < 0]] += proxy
        z = np.clip(z + walsh(gradient) // (step + decay * it), -scale, scale)
    assert int(abs(z).max()) <= scale
    neg = np.maximum(-h, 0)
    totals = np.cumsum(np.sort(neg[bad])[::-1], dtype=np.int64)
    base = int(
        h[ok].sum() - (proxy - 1) * neg[ok].sum() - (proxy - zero) * totals[false - 1]
    )
    limit = proxy * n * scale
    m = int(np.searchsorted(zero * totals, base - limit, side="left")) - false
    value = base - zero * int(totals[false + m - 1])
    assert value > limit and m >= expected
    print("noisy width", r, "load", load, false, m, value, limit, flush=True)
    return m


if __name__ == "__main__":
    for r, m, steps in ((14, 8, 300), (15, 58, 400), (16, 270, 550)):
        bounds, shifts = caps(r)
        (value, i), limit = prev.dual(r, m, steps)
        print("exact", r, bounds, shifts, m, value, limit, i, flush=True)
        assert value > limit
    assert dyadic_exception(24)
    noise()
    affine_rows()
    noisy_walsh(22, 4, 4111, 80, 6, 8, 2, 3660)
    noisy_walsh(25, 5, 12825, 32, 2, 36, 8, 5892)
