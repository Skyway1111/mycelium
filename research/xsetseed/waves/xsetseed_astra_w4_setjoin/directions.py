"""Choose reproducible native bit probes by exact nearest-plane rounding."""
from fractions import Fraction
from pathlib import Path
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "xsetseed_astra_w3_lll"))
from lattice import certificate, dot


def probes(n, k):
    cert = certificate(n, k, True)
    mod = cert["modulus"]
    weights = cert["weights"]
    rows = [[u * w for u, w in zip(row, weights)] for row in cert["basis"]]
    orth = []
    for row in rows:
        v = list(row)
        for o in orth:
            proj = Fraction(dot(v, o), dot(o, o))
            v = [a - proj * b for a, b in zip(v, o)]
        orth.append(v)
    used = set()
    for row in cert["basis"]:
        used.add(row[0])
        yield row[0]
    # Interleave scales and the two diagonal directions.
    for r in sorted(range(k), key=lambda r: (abs(2*r-(k-1)), r)):
        for polarity in (1, -1):
            v = [0, weights[1] * Fraction(mod, 4 << r),
                 polarity * weights[2] * Fraction(mod, 4 << r)]
            for row, o in reversed(list(zip(rows, orth))):
                mult = (Fraction(dot(v, o), dot(o, o)) + Fraction(1, 2)) // 1
                v = [a - mult*b for a, b in zip(v, row)]
            q = abs(int(v[0]) // weights[0])
            if q and q not in used:
                used.add(q)
                yield q


if __name__ == "__main__":
    out = Path(__file__).with_name("directions.txt")
    cases = [(n, min(max(1, (30*n+32)//64//4), n-2*((27*n+32)//64))) for n in range(12,29)]
    cases += [(64,k) for k in range(4,11)]
    with out.open("w") as f:
        for n,k in cases:
            print(n,k,*probes(n,k),file=f)
