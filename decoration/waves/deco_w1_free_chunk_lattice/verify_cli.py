"""Check the public CLI against the independent forward executable. --gpu adds one small launch sequence."""
from itertools import product
from pathlib import Path
import os
import random
import subprocess
import sys

BUILD = Path(__file__).resolve().parent / ".build"
CPU = BUILD / "lattice_finder"
REF = BUILD / "reference"
MASK = (1 << 64) - 1
os.environ["OMP_NUM_THREADS"] = "2"


def output(*args):
    return subprocess.run(list(map(str, args)), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          check=True, text=True).stdout


def forward(s, x, z):
    return int(output(REF, s, x, z).splitlines()[-1].split()[-1])


def parse(result):
    rows = [tuple(map(int, row.split())) for row in result.splitlines()]
    assert len(set(rows)) == len(rows)
    for d, s, x, z in rows:
        assert forward(s, x, z) == d
    return set(rows)


rng = random.Random(118)
edge = (0, -1, 1, (1 << 63) - 1, -(1 << 63), MASK)
for s in edge:
    for x, z in product(edge, repeat=2):
        assert output(CPU, s, x, z) == output(REF, s, x, z)

# Exhaust all reachable target values in a two-world, R=4 search, including duplicate input.
start = (1 << 60) - 2
brute = set()
for h in range(start, start + 2):
    for n in (0, 7):
        s = (h << 4 | n) - (1 << 64)
        for x, z in product(range(-4, 5), repeat=2):
            brute.add((forward(s, x, z), s, x, z))
all_targets = sorted({d for d, _, _, _ in brute})
# >32 entries in one nibble, one in the other; exercises both CUDA paths in a single process.
one = next(d for d in all_targets if d & 15 == 7)
keep = {d for d in all_targets if d & 15 == 0} | {one}
path = BUILD / "verify-targets.txt"
path.write_text("\n".join(map(str, sorted(keep) + [one, one])) + "\n")
expected = {row for row in brute if row[0] in keep}
for exe in [CPU] + ([BUILD / "lattice_finder_cuda"] if "--gpu" in sys.argv else []):
    got = parse(output(exe, "find", "@" + str(path), 4, start, 2))
    assert got == expected
    print(exe.name, len(got), "independently verified tuples, both nibble buckets complete")
assert parse(output(CPU, "origin", "@" + str(path))) == {(d, d, 0, 0) for d in keep}
assert parse(output(CPU, "find", one, 0, one % (1 << 64) >> 4, 1)) == {(one, one, 0, 0)}
assert not output(CPU, "find", one, 0, one % (1 << 64) >> 4, 1, "--non-origin")
for _ in range(16):
    r = rng.choice((64, 625, 100000, 1875000))
    h = rng.getrandbits(60)
    s = h * 16 + rng.randrange(16)
    x, z = rng.choice((-r, r)), rng.choice((-r, r))
    d = forward(s, x, z)
    assert (d, (s ^ (1 << 63)) - (1 << 63), x, z) in parse(output(CPU, "find", d, r, h, 1))
print("216 forward edge cases, origins, top-of-range shards and 16 planted box corners passed")

if "--matrix" in sys.argv:
    import csv
    from benchmark import target_file
    total = 0
    with (BUILD.parent / "matrix.csv").open() as data:
        for row in csv.DictReader(data):
            size = int(row["M"])
            found = parse(output(CPU, "find", target_file(size), row["R"],
                                 row["start"], row["count"], "--non-origin"))
            assert len(found) == int(row["hits"])
            total += len(found)
    print(total, "benchmark tuples reproduced and independently verified by the forward executable")
