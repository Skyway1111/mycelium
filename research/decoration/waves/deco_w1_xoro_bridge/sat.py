"""Full-adder CNF for native outputs, with optional redundant CUDA equations."""

import random
import re
import time

from cuda_graph import BIT, LINES
from model import trace


class Encoding:
    def __init__(self, records, masks, cuda=False):
        self.ids = {}
        self.clauses = []
        self.false = self.var("zero")
        self.clauses.append([-self.false])
        for k, (rec, mask) in enumerate(zip(records, masks), 1):

            def v(word, i, k=k):
                return self.false if i < 0 else self.var(f"S{k}_{word}[{i % 64}]")

            for i in range(64):
                l, h = v("lo", i), v("hi", i)
                ca, cb = v("ca", i - 1), v("cb", i - 1)
                inner = v("is", i)
                rotated = v("is", (i - 17) % 64)
                self.parity([l, h, ca, inner])
                self.parity([l, rotated, cb, v("out", i)])
                self.maj(l, h, ca, v("ca", i))
                self.maj(l, rotated, cb, v("cb", i))
                if mask >> i & 1:
                    self.clauses.append(
                        [v("out", i) * (1 if rec["out"] >> i & 1 else -1)]
                    )
                if k < len(masks):
                    t = v("t", i)
                    self.parity([l, h, t])
                    self.parity([self.var(f"S{k + 1}_hi[{(i + 28) % 64}]"), t])
                    self.parity(
                        [
                            self.var(f"S{k + 1}_lo[{i}]"),
                            v("lo", (i - 49) % 64),
                            t,
                            v("t", i - 21),
                        ]
                    )
        if cuda:
            for name, rhs in LINES:
                if "guess_bits" in rhs or "&" in rhs:
                    continue
                terms = [self.var(t) for t in re.findall(BIT, rhs)] + [self.var(name)]
                # Native parity clauses permit propagation in both directions.
                self.parity(terms)

    def var(self, name):
        return self.ids.setdefault(name, len(self.ids) + 1)

    def parity(self, variables):
        args = [t for t in set(variables) if t != self.false and variables.count(t) % 2]
        for mask in range(1, 1 << len(args)):
            if mask.bit_count() & 1:
                self.clauses.append(
                    [(-a if mask >> i & 1 else a) for i, a in enumerate(args)]
                )

    def maj(self, a, b, c, y):
        for p, q in ((a, b), (a, c), (b, c)):
            self.clauses += [[-p, -q, y], [p, q, -y]]


def backend():
    try:
        from pysat.solvers import Solver
    except ImportError:
        raise SystemExit("Install python-sat (tested 1.9.dev26) for this experiment")
    return Solver


def satbench():
    for case in ("full", "four"):
        for fixed, budget in ((120, 3000), (96, 3000), (64, 3000), (0, 10000)):
            for seed in (0, 1, 2):
                r = random.Random(seed)
                l, h = r.getrandbits(64), r.getrandbits(64)
                masks = (
                    [(1 << 64) - 1] * 2
                    if case == "full"
                    else [0xFFFFFFFF00000000, 0xFFFFFFFE00000000] * 2
                )
                rec = trace(l, h, len(masks))
                enc = Encoding(rec, masks)
                statebits = r.sample(range(128), fixed)
                pins = [
                    enc.ids[f"S1_{('lo', 'hi')[i // 64]}[{i % 64}]"]
                    * (1 if (l, h)[i // 64] >> (i % 64) & 1 else -1)
                    for i in statebits
                ]
                with backend()(name="cadical195", bootstrap_with=enc.clauses) as s:
                    s.conf_budget(budget)
                    t = time.monotonic()
                    status = s.solve_limited(assumptions=pins)
                    stats = s.accum_stats()
                    if status:
                        sol = set(s.get_model())
                        state = [
                            sum(
                                (enc.ids[f"S1_{name}[{i}]"] in sol) << i
                                for i in range(64)
                            )
                            for name in ("lo", "hi")
                        ]
                        assert all(
                            not ((x["out"] ^ y["out"]) & m)
                            for x, y, m in zip(trace(*state), rec, masks)
                        )
                    assert status is not False
                    print(
                        case,
                        fixed,
                        seed,
                        status,
                        stats["conflicts"],
                        stats["decisions"],
                        f"{time.monotonic() - t:.3f}",
                        flush=True,
                    )


if __name__ == "__main__":
    satbench()
