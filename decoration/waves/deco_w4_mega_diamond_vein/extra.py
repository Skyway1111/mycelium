import heapq
import sys
from pathlib import Path
from shortlist import ranked,select
b=Path('.build')
mode=sys.argv[1]
if mode=='targets':
    groups=ranked(sys.argv[2:])
    chosen=[]
    single={}
    corners=[]
    for (name,one,origins),rows in groups.items():
        if name not in ('corner','fcorner'):
            for r in rows[:180]:single.setdefault(r[1],[]).append(r[-1])
        else:corners.extend((r[0],r[1]) for r in rows[:5000])
    Path('results/focus_corners.txt').write_text(''.join(f'{d}\n' for d in dict.fromkeys(d for _,d in sorted(corners,reverse=True))))
    for d in single:chosen.append(d)
    chosen.extend(d for _,d in sorted(corners,reverse=True))
    Path('results/focus_targets.txt').write_text(''.join(f'{d}\n' for d in dict.fromkeys(chosen)))
    (b/'focus.single').write_text(''.join(s for rows in single.values() for s in rows))
    (b/'focus.cornerworlds').write_text(''.join(f'{d} {d} 0 0\n' for d in dict.fromkeys(d for _,d in corners)))
    select(groups,'focus')
elif mode=='relocate':
    singles={}
    for line in open(sys.argv[2]):
        f=line.split()
        if f[0] not in ('mixed','fourMixed','pure','four'):continue
        singles.setdefault(f[2],[]).append(f)
    # Ranked blocks depend on D in the solid model. Keep several independent
    # landscapes for each single-chunk hypothesis.
    seen={};best=[]
    for line in open(sys.argv[3]):
        d,w,x,z=line.split()
        if d not in singles:continue
        n=seen.get(d,0)
        if n>=80:continue
        seen[d]=n+1
        for f in singles[d]:
            best.append('\t'.join(f[:3]+[w,x,z]+f[6:])+'\n')
    (b/'replicas.tsv').write_text(''.join(best))
    groups=ranked([b/'replicas.tsv'])
    select(groups,'replicas')
