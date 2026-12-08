"""Check the independent seed map and every live vanilla RNG draw before publishing."""
import csv
import math
import struct
import subprocess as sp
import sys
from pathlib import Path

header="feature worldSeed cx cz decorationSeed spawn biome block score bones spawnDistance blocks pairwise actualCalls drawStream".split()
rows={}
for filename in sys.argv[1:]:
    for r in csv.DictReader(open(filename),fieldnames=header,delimiter="\t"):
        if r["feature"] not in {"dungeon","cactus","fossil"}: raise ValueError(r)
        key=tuple(r[x] for x in ("feature","worldSeed","cx","cz"))
        if key in rows and rows[key]!=r: raise ValueError(("replay changed",key))
        rows[key]=r

annotations="scope activationPoint farthestSpawner".split()
audit=Path(".build/live_draws.tsv")
terrain=Path(".build/terrain.tsv")
with terrain.open("w") as worlds,audit.open("w") as traces:
    table=csv.DictWriter(worlds,fieldnames=header[:-1]+annotations,delimiter="\t",lineterminator="\n")
    table.writeheader()
    trace=csv.writer(traces,delimiter="\t",lineterminator="\n")
    trace.writerow(["feature","worldSeed","cx","cz","decorationSeed","featureSeed","drawCount","bitsAndValues"])
    count=0; accepted=0
    for r in rows.values():
        feature=r["feature"]; score=int(r["score"]); world=int(r["worldSeed"])
        d=int(r["decorationSeed"]);cx=int(r["cx"]);cz=int(r["cz"])
        ref=sp.check_output([".build/reference",str(world),str(cx),str(cz)],text=True)
        if int(ref.split("=")[-1])!=d: raise ValueError(ref)
        seed=(d+{"dungeon":30003,"fossil":30001,"cactus":90074}[feature]+(1<<63))%(1<<64)-(1<<63)
        draws=r.pop("drawStream")
        pairs=[tuple(map(int,p.split(":"))) for p in draws.split("|") if p]
        data=sp.check_output([".build/legendary_miner","raw"],input=f"{seed} {len(pairs)}\n".encode())
        for (bits,v),(native,) in zip(pairs,struct.iter_unpack(">Q",data),strict=True):
            if native>>(64-bits)!=v: raise ValueError(("live draw mismatch",r))
        count+=len(pairs)
        if score < {"dungeon":3,"fossil":22,"cactus":6}[feature]: continue
        # Recover each reported target from its one-world lattice shard independently.
        radius=max(abs(cx),abs(cz))
        recovered=sp.check_output([".build/finder","find",str(d),str(radius),str((world%(1<<64))>>4),"1"],stderr=sp.DEVNULL,text=True)
        if f"{d} {world} {cx} {cz}" not in recovered.splitlines():raise ValueError("lattice recovery")
        r["scope"]="origin" if radius==0 else "R64" if radius<=64 else "R625" if radius<=625 else "border"
        r["activationPoint"]=r["farthestSpawner"]=""
        if feature=="dungeon":
            blocks=[tuple(map(int,p.split(",")[:3])) for p in r["blocks"].split("|")]
            mid=[(max(a)+min(a)+1)/2 for a in zip(*blocks)]
            far=max(math.dist(mid,[v+0.5 for v in p]) for p in blocks)
            if far>=16:raise ValueError("shared activation point")
            r["activationPoint"]=",".join(f"{v:.1f}" for v in mid)
            r["farthestSpawner"]=f"{far:.4f}"
        accepted+=1
        table.writerow(r)
        trace.writerow([feature,world,cx,cz,d,seed,len(pairs),draws])
    print(f"terrain_checks={len(rows)} trophies={accepted} all_live_draws_compared={count}")
if accepted!=len(rows):
    raise ValueError("a selected trophy failed the terrain replay")
terrain.replace("results/terrain.tsv")
audit.replace("results/live_draws.tsv")
