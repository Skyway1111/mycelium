"""Mine a feature batch and pass its decoration seeds to Wave 1B over a pipe."""
import argparse
import csv
from contextlib import nullcontext
import os
import subprocess as sp
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.chdir(HERE)
BUILD = HERE / ".build"
RESULT = HERE / "results"
COLUMNS = ("decorationSeed", "worldSeed", "chunkX", "chunkZ")


def verified_hits(lines, records, radius, step, index):
    for line in lines.splitlines():
        d, world, x, z = map(int, line.split())
        oracle = sp.check_output([BUILD / "reference", str(world), str(x), str(z)], text=True)
        actual = int(oracle.split("decorationSeed = ")[1])
        if actual != d or max(abs(x), abs(z)) > radius or (radius and not (x or z)):
            raise ValueError((line, oracle))
        row = records[d]
        signed_step = ((10000 * step + (1 << 31)) % (1 << 32)) - (1 << 31)
        feature = (d + index + signed_step) % (1 << 64)
        replay = sp.check_output([BUILD / "feature_miner", "mine", str(feature), "1",
                                  "--index", str(index), "--step", str(step)],
                                 text=True, stderr=sp.DEVNULL, env=dict(os.environ, OMP_NUM_THREADS="1"))
        if list(csv.DictReader(replay.splitlines(), delimiter="\t")) != [row]:
            raise ValueError(("feature mismatch", row, replay))
        yield dict(zip(COLUMNS, (d, world, x, z))) | row


def run(args):
    start_time = time.monotonic()
    RESULT.mkdir(exist_ok=True)
    log = RESULT / (args.label + ".log")
    batch = RESULT / (args.label + "_rolls.tsv")
    stem = ["mine", str(args.first_feature), str(args.trials), "--stride", str(args.stride)]
    if args.box is not None:
        stem = ["box", str(args.box), str(args.radius)]
    shard = [str(args.start), str(args.count)]
    if args.box is not None:
        shard = [str((args.box % (1 << 64)) >> 4), "1"]
    find = [BUILD / "finder", "find", "@/dev/stdin", str(args.radius), *shard]
    if args.radius:
        find.append("--non-origin")
    if args.first:
        find.append("--first")
    with log.open("w") as metrics, (nullcontext() if args.rolls else batch.open("w")) as saved:
        finder = None
        if args.rolls:
            source = open(args.rolls)
        else:
            miner = sp.Popen([BUILD / "feature_miner", *stem, "--step", str(args.step),
                              "--index", str(args.index)], stdout=sp.PIPE, stderr=metrics, text=True)
            source = miner.stdout
        with source:
            rows = csv.DictReader(source, delimiter="\t")
            records = {}
            for row in rows:
                d = int(row["decorationSeed"])
                if d in records:
                    if row != records[d]:
                        raise ValueError(("conflicting rolls", d))
                    continue
                if finder is None:
                    finder = sp.Popen(find, stdin=sp.PIPE, stdout=sp.PIPE, stderr=metrics, text=True)
                records[d] = row
                finder.stdin.write(str(d) + "\n")
            if saved:
                writer = csv.DictWriter(saved, rows.fieldnames, delimiter="\t", lineterminator="\n")
                writer.writeheader()
                writer.writerows(records[key] for key in sorted(records))
        if finder is not None:
            finder.stdin.close()
        if not args.rolls and miner.wait():
            raise RuntimeError("feature miner failed")
        hits = finder.stdout.read() if finder is not None else ""
        if finder is not None and finder.wait():
            raise RuntimeError("finder failed")
    result = list(verified_hits(hits, records, args.radius, args.step, args.index))
    with (RESULT / (args.label + "_worlds.tsv")).open("w") as out:
        fields = [*COLUMNS, *(k for k in rows.fieldnames if k not in COLUMNS)]
        writer = csv.DictWriter(out, fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(result, key=lambda row: (int(row["worldSeed"]), row["chunkX"], row["chunkZ"])))
    with log.open("a") as metrics:
        print(f"pipeline_wall_seconds={time.monotonic() - start_time:.6f}", file=metrics)
    print(f"{args.label} targets={len(records)} reference_and_roll_matches={len(result)}")
    print(log.read_text(), end="")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("label")
    p.add_argument("radius", type=int)
    p.add_argument("start", type=int)
    p.add_argument("count", type=int)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--rolls", type=Path)
    source.add_argument("--box", type=int)
    p.add_argument("--first", action="store_true")
    p.add_argument("--index", type=int, default=2)
    p.add_argument("--step", type=int, default=2)
    p.add_argument("--first-feature", type=int, default=20002)
    p.add_argument("--trials", type=int, default=320_000_000)
    p.add_argument("--stride", type=int, default=16_390_740_445_785_211_216)
    run(p.parse_args())
