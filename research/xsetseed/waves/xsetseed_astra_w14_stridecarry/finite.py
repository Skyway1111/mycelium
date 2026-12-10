"""Integer signed-carry certificates with refined positive and zero multiplicities."""

import importlib.util
import sys
from pathlib import Path

import numpy as np

WAVES = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WAVES / "xsetseed_astra_w10_frontier"))
from sparse_four import carry, smallest_indices, walsh

spec = importlib.util.spec_from_file_location(
    "previous_finite", WAVES / "xsetseed_astra_w13_activeedge" / "finite.py"
)
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)


def dual(r, leaks, special, steps, ray=19, scale=65536):
    ok, f = carry(r)
    n = len(ok)
    good, bad = np.flatnonzero(ok), np.flatnonzero(~ok)
    z = np.clip(f / 16, -1, 1)
    mom, var = np.zeros(n), np.ones(n)
    best = 0
    for it in range(steps + 1):
        h = walsh(np.rint(scale * z).astype(np.int64))
        grad = ok.astype(np.int64)
        for ids, count, weight in (
            (good, len(good), 3),
            (good, 4 * ray + 16, 2),
            (good, 16, 1),
            (good, 1, 3),
            (bad, leaks + 4, 2),
            (bad, special + 4, 1),
            (bad, 4, 3),
        ):
            subset = ids if count == len(ids) else ids[smallest_indices(h[ids], count)]
            grad[subset[h[subset] < 0]] += weight
        best = max(best, int(h @ grad))
        g = walsh(grad).astype(float)
        mom = 0.85 * mom + 0.15 * g
        var = 0.98 * var + 0.02 * g * g
        z = np.clip(z + 0.08 / (1 + it / 160) * mom / np.sqrt(var + 1e-12), -1, 1)
    upper = 10 * n * scale
    print(
        "Walsh width, total cap, doubled cap, lower, upper, ratio",
        r,
        leaks,
        special,
        best,
        upper,
        best / upper,
        flush=True,
    )
    return best > upper


if __name__ == "__main__":
    for r, z in (
        (9, 127),
        (10, 127),
        (11, 127),
        (12, 127),
        (13, 127),
        (14, 131),
        (15, 136),
    ):
        previous.group_certificate(r, [(1, 20, 3), (20, 64, 6), (64, z, 12)])
    assert dual(14, 9, 9, 3800)
    assert dual(15, 92, 92, 12000)
    assert dual(15, 135, 6, 12000)
