"""Read the generated CUDA program as a straight-line Boolean circuit and certify it."""

import random
import re
from functools import reduce
from operator import xor

from model import REF, insert, trace

BIT = r"S[12]_(?:lo|hi|is|ca|cb|out)\[\d+\]"
SRC = (REF / "from2nextlongs.cu").read_text()
LINES = re.findall(r"^\s*(" + BIT + r") = (.*?);", SRC, re.MULTILINE)
GUESS = [name for name, rhs in LINES if "guess_bits" in rhs]
assert len(LINES) == 640 and len(GUESS) == 40


def bits(x):
    while x:
        b = x & -x
        yield b.bit_length() - 1
        x ^= b


class Graph:
    """XOR is canonical over atoms. A nonlinear atom is a majority of affine forms."""

    def __init__(self, out):
        self.gates = {}
        self.inputs = {}
        self.support = [0] + [1 << i for i in range(40)]
        self.values = {
            f"S{s + 1}_out[{i}]": (v >> i) & 1
            for s, v in enumerate(out)
            for i in range(64)
        }
        self.checks = []
        for name, rhs in LINES:
            if "guess_bits" in rhs:
                val = 1 << (int(re.search(r"\[(\d+)\]", rhs)[1]) + 1)
            else:
                args = [self.values[token] for token in re.findall(BIT, rhs)]
                if "&" in rhs:
                    unique = list(dict.fromkeys(re.findall(BIT, rhs)))
                    assert 2 <= len(unique) <= 3
                    val = self.maj(*([self.values[t] for t in unique] + [0])[:3])
                else:
                    val = reduce(xor, args)
            self.values[name] = val
        for s in (1, 2):

            def v(word, i, s=s):
                return 0 if i < 0 else self.values[f"S{s}_{word}[{i % 64}]"]

            for i in range(64):
                l, h, ca, inner, cb, out = [
                    v(w, i) for w in ("lo", "hi", "ca", "is", "cb", "out")
                ]
                ci, co, rotated = v("ca", i - 1), v("cb", i - 1), v("is", (i - 17) % 64)
                self.check(f"{s}:inner{i}", inner ^ l ^ h ^ ci)
                self.check(f"{s}:ca{i}", ca ^ self.maj(l, h, ci))
                self.check(f"{s}:out{i}", out ^ l ^ rotated ^ co)
                self.check(f"{s}:cb{i}", cb ^ self.maj(l, rotated, co))
                if s == 1:
                    t = l ^ h
                    tshift = v("hi", i - 21) ^ v("lo", i - 21)
                    self.check(
                        f"transition:lo{i}",
                        self.values[f"S2_lo[{i}]"]
                        ^ v("lo", (i - 49) % 64)
                        ^ t
                        ^ tshift,
                    )
                    self.check(
                        f"transition:hi{i}", self.values[f"S2_hi[{(i + 28) % 64}]"] ^ t
                    )

    def deps(self, f):
        return reduce(int.__or__, (self.support[i] for i in bits(f)), 0)

    def maj(self, a, b, c):
        for x, y, z in ((a, b, c), (b, c, a), (c, a, b)):
            if x == y:
                return x
            if x ^ y == 1:
                return z
        gate = tuple(sorted((a, b, c)))
        complement = tuple(sorted((a ^ 1, b ^ 1, c ^ 1)))
        neg = complement < gate
        key = complement if neg else gate
        if key not in self.gates:
            i = len(self.support)
            self.gates[key] = i
            self.inputs[i] = key
            self.support.append(self.deps(a) | self.deps(b) | self.deps(c))
        return (1 << self.gates[key]) ^ neg

    def check(self, label, f):
        if f:
            self.checks.append((label, f, self.deps(f)))

    def evaluator(self, lanes, guesses):
        atoms = {0: (1 << lanes) - 1, **{i + 1: v for i, v in guesses.items()}}

        def value(form):
            res = 0
            for i in bits(form):
                if i not in atoms:
                    a, b, c = map(value, self.inputs[i])
                    atoms[i] = (a & b) | ((a ^ b) & c)
                res ^= atoms[i]
            return res

        return value


def known_guess(rec):
    result = 0
    for i, name in enumerate(GUESS):
        s, word, k = re.fullmatch(r"S(\d)_(\w+)\[(\d+)\]", name).groups()
        result |= ((rec[int(s) - 1][word] >> int(k)) & 1) << i
    return result


def certify():
    ids = {}

    def name(k, w, i):
        return f"S{k}_{w}[{i % 64}]"

    def form(names):
        return reduce(xor, (1 << ids.setdefault(v, len(ids)) for v in names), 0)

    basis = {}
    majority = {}
    for k in (1, 2):
        for i in range(64):
            n = lambda w, j=i, k=k: name(k, w, j)
            l, h, inner, out = [n(w) for w in ("lo", "hi", "is", "out")]
            ci = [n("ca", i - 1)] if i else []
            co = [n("cb", i - 1)] if i else []
            rot = n("is", i - 17)
            insert(basis, form([inner, l, h] + ci))
            insert(basis, form([out, l, rot] + co))
            majority[n("ca")] = set([l, h] + ci)
            majority[n("cb")] = set([l, rot] + co)
            if k == 1:
                insert(basis, form([name(2, "hi", i + 28), l, h]))
                shift = [n("lo", i - 21), n("hi", i - 21)] if i >= 21 else []
                insert(basis, form([name(2, "lo", i), n("lo", i - 49), l, h] + shift))
    solved = {name(k, "out", i) for k in (1, 2) for i in range(64)}
    counts = [0, 0, 0]
    for dest, rhs in LINES:
        used = re.findall(BIT, rhs)
        assert dest not in solved and set(used) <= solved
        if "guess_bits" in rhs:
            assert rhs == f"guess_bits[{counts[0]}]"
            counts[0] += 1
        elif "&" in rhs:
            inputs = majority[dest]
            assert set(used) == inputs
            for assignment in range(1 << len(inputs)):
                values = {
                    n: (assignment >> i) & 1 for i, n in enumerate(sorted(inputs))
                }
                expr = re.sub(BIT, lambda m, values=values: str(values[m[0]]), rhs)
                assert re.fullmatch(r"[01&| ()]+", expr)
                assert eval(expr, {"__builtins__": {}}, {}) == int(
                    sum(values.values()) >= 2
                )
            counts[1] += 1
        else:
            assert re.fullmatch(BIT + r"(?: \^ " + BIT + r")*", rhs)
            assert not insert(basis, form([dest] + used)), (dest, rhs)
            counts[2] += 1
        solved.add(dest)
    print(
        "universally certified guess/majority/XOR assignments:",
        counts,
        "linear rank",
        len(basis),
    )


def verify():
    rng = random.Random(728)
    for _ in range(40):
        rec = trace(rng.getrandbits(64), rng.getrandbits(64), 2)
        g = Graph([r["out"] for r in rec])
        guess = known_guess(rec)
        val = g.evaluator(1, {i: (guess >> i) & 1 for i in range(40)})
        for key, form in g.values.items():
            s, word, k = re.fullmatch(r"S(\d)_(\w+)\[(\d+)\]", key).groups()
            assert val(form) == (rec[int(s) - 1][word] >> int(k)) & 1
        assert not any(val(f) for _, f, _ in g.checks)
    print(
        "40 native states: all 640 generated assignments per state and both outputs verified"
    )


if __name__ == "__main__":
    certify()
    verify()
    g = Graph([r["out"] for r in trace(37487523849688, 93853642557666, 2)])
    print("schedule:", ", ".join(GUESS))
    print("residuals:", sorted((s.bit_count(), lbl) for lbl, _, s in g.checks))
