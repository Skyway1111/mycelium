"""Read every CPU tuple, generate its vanilla 1.21 chunk, and save placement and block evidence."""
import csv
import math
import subprocess
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"


def main(paths=None, output=OUT / "terrain.tsv"):
    grouped = defaultdict(list)
    rows = {}
    for path in (sorted(OUT.glob("*_worlds.tsv")) if paths is None else paths):
        with path.open() as f:
            for row in csv.DictReader(f, delimiter="\t"):
                w, cx, cz, ox, oz, y = (int(row[k]) for k in
                    ("worldSeed", "chunkX", "chunkZ", "offsetX", "offsetZ", "scoreY"))
                pos = (cx * 16 + ox, y, cz * 16 + oz)
                grouped[w].append(pos)
                rows[w, *pos] = (path.name.removesuffix("_worlds.tsv"), row)
    lines = [" ".join(map(str, (w, *(v for p in positions for v in p))))
             for w, positions in grouped.items()]
    cmd = [ROOT / "game.sh", "1.21", "TerrainProbe"]
    log = subprocess.check_output(cmd, input="\n".join(lines) + "\n", text=True)
    fields = ("hunt", "worldSeed", "chunkX", "chunkZ", "decorationSeed", "featureSeed", "scoreY",
              "originX", "originZ", "spawnX", "spawnY", "spawnZ", "spawnDistanceXZ",
              "biome", "placeReturned", "amethystBlocks", "buddingBlocks", "calciteBlocks", "nearestBuddingXYZ")
    with output.open("w") as out:
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow(fields)
        for line in log.splitlines():
            if not line.startswith("PROBE\t"):
                continue
            _, w, x, y, z, sx, sy, sz, biome, amethyst, budding, calcite, closest, placed = line.split("\t")
            label, row = rows.pop(tuple(map(int, (w, x, y, z))))
            distance = math.hypot(int(x) - int(sx), int(z) - int(sz))
            writer.writerow((label, w, row["chunkX"], row["chunkZ"], row["decorationSeed"], row["featureSeed"],
                             y, x, z, sx, sy, sz, f"{distance:.2f}", biome, placed, amethyst, budding, calcite, closest))
    if rows:
        raise RuntimeError(("missing generated chunks", rows))


if __name__ == "__main__":
    main()
