"""Reproduce the CPU benchmark from this directory after make cpu."""
import argparse
import csv
import os
from pathlib import Path
import random
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / ".build"
RADII = (1875000, 100000, 10000, 1000, 625, 64)
SIZES = (1, 100, 10000, 1000000)
TARGET_SEED = 0x1B18


def target_file(size, same_nibble=False):
    path = BUILD / f"bench-{size}{'-bucket' if same_nibble else ''}.txt"
    if not path.exists():
        rng = random.Random(TARGET_SEED)
        with path.open("w") as out:
            for _ in range(size):
                d = rng.getrandbits(64)
                print(d & ~15 if same_nibble else d, file=out)
    return "@" + str(path)


def trial(size, radius, count, first=False, grouped=False, start=0, target=None):
    cmd = [BUILD / "lattice_finder", "find", target if target is not None else target_file(size, grouped),
           str(radius), str(start), str(count), "--non-origin"]
    cmd += ["--first"] if first else ["--summary"]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    if proc.stdout.strip():
        d, s, x, z = proc.stdout.split()
        ref = subprocess.check_output([BUILD / "reference", s, x, z], text=True)
        assert int(ref.split()[-1]) == int(d)
    data = dict(item.split("=") for item in proc.stderr.split())
    return dict(M=size, R=radius, grouped=int(grouped), start=start, count=count,
                **data, tuple=proc.stdout.strip())


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("mode", choices=("matrix", "near", "bucket", "firsts", "replay"))
    opts = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    os.environ.setdefault("OMP_PROC_BIND", "close")
    os.environ.setdefault("OMP_PLACES", "cores")
    rows = []
    if opts.mode == "matrix":
        for size, count in zip(SIZES, (32000000, 2000000, 262144, 4096)):
            for radius in RADII:
                rows.append(trial(size, radius, count))
    elif opts.mode == "near":
        for radius in (625,):
            rows.append(trial(10000, radius, 1 << 36, first=True))
    elif opts.mode == "firsts":
        for size, radius in ((1, 1875000), (1, 100000), (1, 10000), (10000, 1000)):
            rows.append(trial(size, radius, 1 << 40, first=True))
    elif opts.mode == "replay":
        with (ROOT / "near.csv").open() as src:
            d, s, _, _ = next(csv.DictReader(src))["tuple"].split()
        rows.append(trial(1, 625, ((int(s) & ((1 << 64) - 1)) >> 4) + 1, first=True, target=d))
    else:
        for size, count in zip(SIZES[1:], (16000000, 262144, 4096)):
            rows.append(trial(size, 625, count, grouped=True))
    writer = csv.DictWriter(sys.stdout, rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
