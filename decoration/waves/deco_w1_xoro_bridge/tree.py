"""Estimate exact DFS node counts from uniform prefixes, with bounded sampling error."""

import argparse
import math
import random

from cuda_graph import GUESS
from model import trace
from sat import Encoding, backend

# Pilot order selected by greedy backward deletion on independent samples.
# Tune independently with --train. The evaluation uses independent labeled outputs.
ORDER = [
    39,
    38,
    36,
    35,
    34,
    32,
    31,
    30,
    29,
    28,
    24,
    23,
    22,
    21,
    20,
    19,
    18,
    16,
    15,
    14,
    13,
    12,
    11,
    10,
    9,
    5,
    4,
    2,
    0,
    25,
    26,
    27,
    37,
    33,
    6,
    17,
    3,
    1,
    8,
    7,
]


def train():
    rng = random.Random(347055)
    rec = trace(rng.getrandbits(64), rng.getrandbits(64), 2)
    enc = Encoding(rec, [(1 << 64) - 1] * 2, True)
    available = list(range(40))
    backwards = []
    ids = [enc.ids[g] for g in GUESS]
    with backend()(name="g4", bootstrap_with=enc.clauses) as s:
        while available:
            draws = [
                [ids[i] * rng.choice((-1, 1)) for i in available] for _ in range(96)
            ]
            best = min(
                (sum(s.propagate(row[:j] + row[j + 1 :])[0] for row in draws), j)
                for j in range(len(available))
            )
            backwards.append(available.pop(best[1]))
    return backwards[::-1]


def evaluate(s, ids, draws, rng):
    # Nodes counted with root=1, two children per surviving prefix.
    # Depth k has mass 2^k/(2^m-1), where m is the prefix length.
    good = 0
    for _ in range(draws):
        k = rng.randrange(1, (1 << len(ids))).bit_length() - 1
        word = rng.getrandbits(k)
        good += s.propagate(
            [v * (1 if word >> i & 1 else -1) for i, v in enumerate(ids[:k])]
        )[0]
    return good


def tail(s, assigned, remaining, result):
    ok, props = result
    if not ok:
        return 0, 0
    implied = {abs(x) for x in props}
    free = [v for v in remaining if v not in implied]
    if not free:
        return 0, 0
    # Probe up to two possible splits. Prefer a failed branch, then more implications.
    candidates = []
    probes = 0
    for v in free[:2]:
        children = [s.propagate(assigned + [q]) for q in (v, -v)]
        probes += 2
        score = (sum(not ok for ok, _ in children), sum(len(p) for _, p in children))
        candidates.append((score, v, children))
        if score[0]:
            break
    _, v, children = max(candidates, key=lambda row: row[0])
    nodes = 2
    for q, r in zip((v, -v), children):
        n, p = tail(s, assigned + [q], [w for w in free if w != v], r)
        nodes += n
        probes += p
    return nodes, probes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--draws", type=int, default=20000)
    ap.add_argument("--outputs", type=int, default=8)
    opts = ap.parse_args()
    if opts.train:
        print(train())
        return
    for tag, order in [
        ("source", list(range(40))),
        ("reordered", ORDER),
        ("dynamic", ORDER),
    ]:
        hits = 0
        tails = probes = 0
        m = 35 if tag == "dynamic" else 40
        print(tag, flush=True)
        for seed in range(opts.outputs):
            r = random.Random(852701 + seed)
            rec = trace(r.getrandbits(64), r.getrandbits(64), 2)
            enc = Encoding(rec, [(1 << 64) - 1] * 2, True)
            with backend()(name="g4", bootstrap_with=enc.clauses) as s:
                ids = [enc.ids[GUESS[i]] for i in order]
                rng = random.Random(905 + seed)
                hits += evaluate(s, ids[:m], opts.draws, rng)
                if m < 40:
                    for _ in range(opts.draws):
                        word = rng.getrandbits(m)
                        prefix = [
                            v * (1 if word >> i & 1 else -1)
                            for i, v in enumerate(ids[:m])
                        ]
                        nodes, checks = tail(s, prefix, ids[m:], s.propagate(prefix))
                        tails += nodes
                        probes += checks
        n = opts.outputs * opts.draws
        err = math.sqrt(math.log(80) / (2 * n))
        p = hits / n
        mean = 1 + 2 * ((1 << m) - 1) * p + (1 << m) * tails / n
        radius = err * (
            2 * ((1 << m) - 1) + (1 << m) * ((2 ** (41 - m) - 2) if m < 40 else 0)
        )
        calls = 1 + 2 * ((1 << m) - 1) * p + (1 << m) * probes / n
        print(
            "trials",
            n,
            "hit",
            hits,
            "log2 mean nodes",
            round(math.log2(mean), 4),
            "95% Hoeffding interval",
            round(math.log2(mean - radius), 4),
            round(math.log2(mean + radius), 4),
            "log2 mean UP calls",
            round(math.log2(calls), 4),
            flush=True,
        )


if __name__ == "__main__":
    main()
