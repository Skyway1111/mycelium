"""Unsigned Minecraft reference and GF(2) row operations. Bit 0 is the LSB."""

from pathlib import Path

HERE = Path(__file__).resolve().parent
REF = HERE.parents[1] / "ref"
M = (1 << 64) - 1
U = (1 << 32) - 1
S = 0x6A09E667F3BCC909
G = 0x9E3779B97F4A7C15
K1 = 0xBF58476D1CE4E5B9
K2 = 0x94D049BB133111EB


def rot(x, d):
    return ((x << d) & M) | (x >> (64 - d))


def mix(x):
    x = (x ^ (x >> 30)) * K1 & M
    x = (x ^ (x >> 27)) * K2 & M
    return x ^ (x >> 31)


def unmix(x):
    for r, k in [(31, K2), (27, K1), (30, 1)]:
        x ^= x >> r
        x ^= x >> (r * 2)
        x = x * pow(k, -1, 1 << 64) & M
    return x


def init(seed):
    u = seed ^ S
    return mix(u), mix((u + G) & M)


def step(l, h):
    t = l ^ h
    return rot(l, 49) ^ t ^ ((t << 21) & M), rot(t, 28)


def trace(l, h, n=4):
    records = []
    for _ in range(n):
        inner = (l + h) & M
        rotated = rot(inner, 17)
        out = (rotated + l) & M
        # Carry OUT of each column, including bit 63.
        ca = (l & h) | ((l | h) & ~inner)
        cb = (rotated & l) | ((rotated | l) & ~out)
        records.append(dict(lo=l, hi=h, ca=ca, cb=cb, **{"is": inner}, out=out))
        l, h = step(l, h)
    return records


def pack(h, l):
    return (((h - (l >> 31)) << 32) | l | 1) & M


def unpack(v):
    low = v & U
    return ((v >> 32) + (low >> 31)) & U, low


def coeffs(s):
    q = [r["out"] >> 32 for r in trace(*init(s))]
    return pack(*q[:2]), pack(*q[2:])


def deco(s, x, z):
    a, b = coeffs(s)
    return (16 * (x * a + z * b) & M) ^ s


def insert(basis, row):
    while row:
        i = row.bit_length() - 1
        if i not in basis:
            basis[i] = row
            return True
        row ^= basis[i]
    return False


def rank(rows):
    basis = {}
    for row in rows:
        insert(basis, row)
    return len(basis)


def linear_states(n):
    lo = [1 << i for i in range(64)]
    hi = [1 << (64 + i) for i in range(64)]
    for _ in range(n):
        yield lo, hi
        t = [x ^ y for x, y in zip(lo, hi)]
        lo = [
            lo[(i - 49) % 64] ^ t[i] ^ (t[i - 21] if i >= 21 else 0) for i in range(64)
        ]
        hi = [t[(i - 28) % 64] for i in range(64)]
