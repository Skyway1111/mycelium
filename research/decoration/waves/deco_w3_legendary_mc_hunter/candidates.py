"""Join miner rows with Wave 1B finder tuples or use W=D at the origin."""
import argparse
import signal
signal.signal(signal.SIGPIPE,signal.SIG_DFL)
import csv
p=argparse.ArgumentParser()
p.add_argument("feature",choices=["dungeon","cactus","fossil"])
p.add_argument("rolls")
p.add_argument("--hits")
p.add_argument("--box",type=int)
args=p.parse_args()
with open(args.rolls) as f:
    data=list(csv.DictReader(f,delimiter="\t"))
seen=set()
def emit(r,w,cx,cz):
    if (w,cx,cz) in seen: return
    seen.add((w,cx,cz))
    a=r["rolls"].split("|")[0].split(",")
    if args.feature=="dungeon": x,y,z,rx,rz,_=a
    elif args.feature=="cactus": _,x,z=a; y=rx=rz=0
    else: x,y,z=r["x"],r["y"],r["z"]; rx=rz=0
    print(args.feature,w,cx,cz,x,y,z,rx,rz,r["decorationSeed"],r["score"],r["x"],r["y"],r["z"],r["rolls"])
if args.hits:
    lookup={r["decorationSeed"]:r for r in data}
    with open(args.hits) as f:
        tuples=[line.split() for line in f if line.strip()]
    tuples.sort(key=lambda h:-int(lookup[h[0]]["score"]))
    for d,w,cx,cz,*_ in tuples: emit(lookup[d],w,cx,cz)
else:
    for r in data: emit(r,r.get("worldSeed",r["decorationSeed"]) if args.box is None else args.box,r["cx"],r["cz"])
