"""Integer Walsh certificates with limits on all four-name intersections."""

from pathlib import Path
import sys
import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "xsetseed_astra_w10_frontier")
)
from sparse_four import carry, walsh, smallest_indices


def certificate(r, leaks, steps, four=16, special=None):
    ok, sp = carry(r)
    n = len(ok)
    bad, good = np.flatnonzero(~ok), np.flatnonzero(ok)
    z = np.clip(sp / 16, -1, 1)
    mom, var = np.zeros(n), np.ones(n)
    best = 0
    for it in range(steps + 1):
        h = walsh(np.rint(4096 * z).astype(np.int64))
        extra = [
            (good, 5),
            (good[smallest_indices(h[good], four)], 4),
            (bad[smallest_indices(h[bad], 4)], 3),
            (bad[smallest_indices(h[bad], 4 + leaks)], 2 if special is not None else 3),
        ]
        if special is not None:
            extra.append((bad[smallest_indices(h[bad], 4 + special)], 1))
        grad = ok.astype(np.int32)
        for ids, weight in extra:
            grad[ids[h[ids] < 0]] += weight
        value = int(h @ grad)
        best = max(best, value)
        g = walsh(grad).astype(float)
        mom = 0.85 * mom + 0.15 * g
        var = 0.98 * var + 0.02 * g * g
        z = np.clip(z + 0.08 / (1 + it / 160) * mom / np.sqrt(var + 1e-12), -1, 1)
    print(
        "exact dual",
        r,
        leaks,
        special,
        best,
        10 * n * 4096,
        best / (n * 4096),
        flush=True,
    )
    return best


def group_certificate(r, plan):
    ok, sp = carry(r)
    n, degree = len(ok), int(ok.sum())
    corr = walsh(sp * sp) // n
    indices = np.arange(n)
    for h, (last, z, edits) in enumerate(plan, 1):
        b = z - last + 1
        top = int(np.partition(corr, n - z)[-z:].sum())
        screened = np.flatnonzero(2 * (degree - corr) * (b - edits) <= 2 * top)
        checked = 0
        for d in screened:
            d = int(d)
            if d == 0 or d > int(f"{d:0{r - 1}b}"[::-1], 2):
                continue
            delta = ok ^ ok[indices ^ d]
            occ = walsh(walsh(delta.astype(np.int64)) * sp) // n
            threshold = b - edits
            if int(np.partition(occ, n - z)[-z:].sum()) >= int(delta.sum()) * threshold:
                weights = delta.astype(float)
                for trial in range(60):
                    ints = np.rint(4096 * weights).astype(np.int64)
                    occ = walsh(walsh(ints) * sp) // n
                    ids = smallest_indices(-occ, z)
                    if int(occ[ids].sum()) < int(ints.sum()) * threshold:
                        break
                    indicator = np.zeros(n, dtype=np.int64)
                    indicator[ids] = 1
                    gradient = walsh(walsh(indicator) * sp) // n
                    weights[delta] *= np.exp(
                        -0.04 * (gradient[delta] - gradient[delta].min())
                    )
                    weights /= weights.max()
                else:
                    raise AssertionError((r, h, z, d))
            checked += 1
        if h < 3:
            print("duplicate exclusions", r, h, z, checked)
            continue
        # Add a nonnegative Walsh multiplier to the correlation upper bound.
        y = np.zeros(n)
        mom, var = np.zeros(n), np.ones(n)
        target = (b + 1) * z * degree - 4 * (b - 3) * n
        best = z * 128 * top
        for i in range(221):
            weights = np.rint(128 * y).astype(np.int64)
            assert np.all(weights >= 0)
            v = 128 * corr + walsh(weights)
            ids = smallest_indices(-v, z)
            best = min(best, z * int(v[ids].sum()))
            g = np.zeros(n, dtype=np.int32)
            g[ids] = 1
            g = walsh(g)
            mom = 0.86 * mom + 0.14 * g
            var = 0.99 * var + 0.01 * g * g
            y = np.maximum(0, y - 0.2 / (1 + i / 35) * mom / np.sqrt(var))
            y[0] = 0
        print("whole", r, z, checked, best, 128 * target, flush=True)
        assert best < 128 * target


if __name__ == "__main__":
    if "--noise" in sys.argv:
        import importlib.util

        path = (
            Path(__file__).resolve().parents[1]
            / "xsetseed_astra_w12_twosided"
            / "finite.py"
        )
        spec = importlib.util.spec_from_file_location("previous_noise", path)
        noise = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(noise)
        assert noise.noisy_walsh(22, 4, 4111, 135, 6, 8, 2, 3977) >= 3977
        assert noise.noisy_walsh(25, 5, 12825, 58, 2, 36, 8, 7424) >= 7424
    else:
        for r, z in (
            (9, 146),
            (10, 146),
            (11, 146),
            (12, 146),
            (13, 146),
            (14, 146),
            (15, 151),
            (16, 170),
        ):
            group_certificate(r, [(1, 23, 3), (23, 79, 6), (79, z, 12)])
        for r, m, steps in ((14, 9, 3200), (15, 89, 1600), (16, 169, 450)):
            assert certificate(r, m, steps) > 10 * (1 << (r - 1)) * 4096
