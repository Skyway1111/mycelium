"""Forward-mine a fixed world's R=625 box and recover each target with Wave 1B."""
import csv
import subprocess as sp
import sys
from pathlib import Path
feature,base,worlds=sys.argv[1:]
cutoff={"dungeon":3,"fossil":22,"cactus":6}[feature]
root=Path(".build")/f"box_{feature}_{base}"
root.mkdir(exist_ok=True)
with (root/"candidates").open("w") as out,(root/"timing").open("w") as log:
    for i in range(int(worlds)):
        w=(int(base)+16*i)%(1<<64)
        signed=w if w<1<<63 else w-(1<<64)
        rows=root/f"{w}.tsv"
        with rows.open("w") as f: sp.run([".build/legendary_miner",feature,"box",str(w), "625",str(cutoff)], stdout=f,stderr=log,check=True)
        d=list(csv.DictReader(rows.open(),delimiter="\t"))
        if not d: continue
        targets=root/"targets"
        targets.write_text("".join(r["decorationSeed"]+"\n" for r in d))
        hits=root/"hits"
        with hits.open("w") as f: sp.run([".build/finder","find","@"+str(targets),"625",str(w>>4),"1","--non-origin"],stdout=f,stderr=log,check=True)
        expected={(r["decorationSeed"],str(signed),r["cx"],r["cz"]) for r in d}
        if {tuple(h.split()) for h in hits.read_text().splitlines()}!=expected: raise ValueError("box replay")
        sp.run([sys.executable,"candidates.py",feature,rows,"--hits",hits],stdout=out,check=True)
        out.flush()
