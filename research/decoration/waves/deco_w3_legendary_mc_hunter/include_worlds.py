"""Add named, verified box hits to the launch lists using the same native miner."""
import csv
import os
import subprocess
from pathlib import Path

root=Path("results")
for feature in ("cactus","dungeon","fossil"):
    rolls=root/f"{feature}_rolls.tsv"
    with rolls.open() as f:
        reader=csv.DictReader(f,delimiter="\t")
        fields=reader.fieldnames
        rows={r["decorationSeed"]:r for r in reader}
    existing=set(rows)
    if feature=="cactus":existing.update((root/"cactuswild_targets.txt").read_text().split())
    with (root/"terrain.tsv").open() as f:
        for world in csv.DictReader(f,delimiter="\t"):
            d=world["decorationSeed"]
            if world["feature"]!=feature or d in existing:continue
            i=(int(d)//16 * pow(16390740445785211216//16,-1,1<<60))%(1<<60)
            result=subprocess.check_output([".build/legendary_miner",feature,"mine",str(i),"1",str({"cactus":6,"fossil":22,"dungeon":3}[feature])],
                env={**os.environ,"OMP_NUM_THREADS":"1"},text=True,stderr=subprocess.DEVNULL)
            r,=csv.DictReader(result.splitlines(),delimiter="\t")
            assert r["decorationSeed"]==d
            for column in ("cx","cz","worldSeed"):r[column]=world[column]
            rows[d]=r
            existing.add(d)
    ordered=sorted(rows.values(), key=lambda r:(-int(r["score"]),r["decorationSeed"]))
    with rolls.open("w") as f:
        writer=csv.DictWriter(f,fieldnames=fields,delimiter="\t",lineterminator="\n")
        writer.writeheader()
        writer.writerows(ordered)
    (root/f"{feature}_targets.txt").write_text("".join(r["decorationSeed"]+"\n" for r in ordered))
