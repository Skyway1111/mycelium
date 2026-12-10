"""Shared arithmetic and independent reference scan from the preceding waves."""
from pathlib import Path
import sys

WAVES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WAVES / "xsetseed_astra_w19_coupled_scale"))
from hull import Elim, band, inverse_mixer, lin, mix, shifts, translation
from adaptive import gray, invshift, pos
from verify import oracle
from audit import matrix


def saddle_dimension(n):
    """Round n(B-1)/(2B-1) to nearest, where B^128 = 2^113."""
    lo, hi = 0, (n + 1) // 2
    while lo < hi:
        k = (lo + hi + 1) // 2
        if (2*n - 4*k + 2)**128 * 2**113 >= (2*n - 2*k + 1)**128:
            lo = k
        else:
            hi = k - 1
    return lo
