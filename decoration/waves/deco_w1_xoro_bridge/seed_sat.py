"""Bounded Z3 experiments on the exact single-chunk bit-vector equation."""

import random

import z3

from model import K1, K2, G, S, deco


def observation(s, x, z):
    def mix(v):
        v = (v ^ z3.LShR(v, 30)) * K1
        v = (v ^ z3.LShR(v, 27)) * K2
        return v ^ z3.LShR(v, 31)

    u = s ^ S
    l, h = mix(u), mix(u + G)
    outs = []
    for _ in range(4):
        outs.append(z3.Extract(63, 32, z3.RotateLeft(l + h, 17) + l))
        t = l ^ h
        l, h = z3.RotateLeft(l, 49) ^ t ^ (t << 21), z3.RotateLeft(t, 28)

    def pack(h, l):
        return ((z3.SignExt(32, h) << 32) + z3.SignExt(32, l)) | 1

    return (16 * (x * pack(*outs[:2]) + z * pack(*outs[2:]))) ^ s


if __name__ == "__main__":
    for x, z in ((1, 0), (5, -3)):
        r = random.Random(2081)
        for extra in (59, 51, 0):
            s0 = r.getrandbits(64)
            sym = z3.BitVec("world", 64)
            d = deco(s0, x, z)
            expr = observation(sym, x, z)
            assert (
                z3.simplify(z3.substitute(expr, (sym, z3.BitVecVal(s0, 64)))).as_long()
                == d
            )
            known = r.sample(range(5, 64), extra) + list(range(5))
            mask = sum(1 << i for i in known)
            solver = z3.SolverFor("QF_BV")
            # Resource limit is deterministic for the pinned solver build.
            solver.set(rlimit=1000000)
            solver.add(expr == d, sym & mask == s0 & mask)
            status = solver.check()
            if status == z3.sat:
                assert deco(solver.model()[sym].as_long(), x, z) == d
            assert status != z3.unsat
            print(
                x,
                z,
                "free",
                64 - len(known),
                status,
                "" if status != z3.unknown else solver.reason_unknown(),
                flush=True,
            )
