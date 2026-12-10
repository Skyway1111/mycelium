"""Cross-check the C++ executable, Lean witnesses, and seed/coordinate identities."""

import math
import random
import re
import subprocess
import tempfile
from pathlib import Path

from model import HERE, REF, G, M, S, coeffs, deco, init, trace, unmix, unpack

LEAN = Path(
    "/home/Matthew/.t3/userdata/attachments/a26339b2-c49d-485b-9027-1191207dca93-88b7a56a-0ac3-43e8-b97d-7610be449dee-lean.lean"
)


def from_double(d1, d2):
    y = d1 ^ d2
    for shift in (1, 2, 4, 8, 16, 32):
        y ^= (y << shift) & M
    return d1 ^ y


def from_scaled(d1, d2, k, offset=0):
    """Recover the common seed modulo any width where Y2 = k*Y1 + offset, even k."""
    assert k % 2 == 0
    y = 0
    for _ in range(64):
        y = (d1 ^ d2 ^ (k * y + offset)) & M
    return d1 ^ y


def from_three(rows, width=64):
    """Lift (a,b,s>>4) from three rows of odd binary determinant."""
    a = b = t = 0
    low = rows[0][2] & 15
    for i in range(width - 4):
        step = 1 << i
        candidates = [
            (a ^ (da * step), b ^ (db * step), t ^ (dt * step))
            for da in range(2)
            for db in range(2)
            for dt in range(2)
        ]
        ((a, b, t),) = [
            p
            for p in candidates
            if all(
                not (((p[0] * x + p[1] * z) ^ p[2] ^ (d >> 4)) & step)
                for x, z, d in rows
            )
        ]
    return a, b, (t << 4) | low


def run():
    rng = random.Random(15291)
    lean = LEAN.read_text()
    rows = re.findall(
        r"\((\d+), (\d+), (\d+), (\d+), (\d+)\)",
        lean.split("def ablationWitness")[1].split("def ablationEntryOk")[0],
    )
    for names, bit in [("col", 44), ("drop32", 32)]:
        vals = [
            int(re.search(r"def " + names + k + r" : Word := (\w+)", lean)[1], 0)
            for k in ["Lo₁", "Hi₁", "Lo₂", "Hi₂"]
        ]
        rows.append((bit, *vals))
    mask = (1 << 45) - 1
    for entry in rows:
        bit, l, h, ll, hh = map(int, entry)
        assert ((l ^ ll) & mask) == 1 << bit
        assert [r["out"] for r in trace(l, h, 2)] == [
            r["out"] for r in trace(ll, hh, 2)
        ]
    assert {int(x[0]) for x in rows} == set(range(45))
    total = 0
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        exe = Path(tmp) / "reference"
        subprocess.run(
            [
                "g++",
                "-std=c++20",
                "-fwrapv",
                "-O2",
                str(REF / "worldtodecoration.cpp"),
                "-o",
                str(exe),
            ],
            check=True,
        )
        for s in [0, 1, M, 1 << 63] + [rng.getrandbits(64) for _ in range(124)]:
            l, h = init(s)
            assert (unmix(l) ^ S) == s and unmix(h) == (unmix(l) + G) & M
            a, b = coeffs(s)
            for i, v in enumerate((a, b)):
                raw = [r["out"] >> 32 for r in trace(l, h)][2 * i : 2 * i + 2]
                assert unpack(v) == (raw[0], raw[1] | 1)
            x, z = (rng.randrange(-400000, 400001) for _ in range(2))
            d = deco(s, x, z)
            vals = subprocess.check_output(
                [str(exe), str(s), str(x), str(z)], text=True
            )
            assert [int(j) & M for j in re.findall(r"= (-?\d+)", vals)] == [a, b, d]
            g = math.gcd(16 * x, 16 * z, 1 << 64)
            mask = min(2 * g, 1 << 64) - 1
            assert ((d ^ s ^ (16 * (x + z))) & mask) == 0
            for k in (0, 2, -6, 14, 256):
                assert from_scaled(d, deco(s, k * x, k * z), k) == s
            rx, rz = rng.randrange(-10, 11) << 12, rng.randrange(-10, 11) << 12
            k = 6
            near = deco(s, k * x + rx, k * z + rz)
            near_mask = min(1 << 64, math.gcd(32 * rx, 32 * rz, 1 << 64)) - 1
            assert not ((from_scaled(d, near, k, 16 * (rx + rz)) ^ s) & near_mask)
            doubled = deco(s, 2 * x, 2 * z)
            assert from_double(d, doubled) == s
            assert (doubled ^ ((2 * d) & M)) == (s ^ ((2 * s) & M))
            axis = deco(s, 1, 0)
            assert ((axis ^ ((a & 0xFFFFFFFF) << 4)) ^ s) & ((1 << 36) - 1) == 0
            rows3 = [(x, z, deco(s, x, z)) for x, z in [(3, 2), (-2, 5), (1, 1)]]
            assert from_three(rows3) == (a % (1 << 60), b % (1 << 60), s)
            total += 1
    # An arbitrary high half at the doubled chunk plus the first seed low five gives rank 37.
    from model import rank

    assert (
        rank([1 << i for i in range(5)] + [(3 << (i - 1)) for i in range(32, 64)]) == 37
    )
    # Exhaust the projected odd-multiplier fiber for every coordinate at tiny width.
    width = 8
    for x in range(16):
        for z in range(16):
            counts = {}
            for a in range(1, 1 << width, 2):
                for b in range(1, 1 << width, 2):
                    v = 16 * (x * a + z * b) % (1 << width)
                    counts[v] = counts.get(v, 0) + 1
            g = math.gcd(32 * x, 32 * z, 1 << width)
            assert len(counts) == (1 << width) // g
            assert all(
                v % g == 16 * (x + z) % g and n == g * (1 << (width - 2))
                for v, n in counts.items()
            )
    print(
        f"{total} C++ triples, 45 Lean mask deletions plus low44 collision, 640 scaled inversions, 128 near-scaled/partial and three-chunk lifts, 256 exhaustive 8-bit coordinate fibers passed"
    )


if __name__ == "__main__":
    run()
