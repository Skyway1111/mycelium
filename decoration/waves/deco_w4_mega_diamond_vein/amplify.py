import heapq
from collections import defaultdict
from pathlib import Path
import sys
groups=defaultdict(list)
for path in sys.argv[1:]:
    for line in open(path):
        f=line.split()
        x,z=int(f[6]),int(f[8])
        if max(x,z)<11 and f[0] not in ('mixed','fourMixed'): continue
        row=(int(f[1]),int(f[2]))
        k=f[0];n=70 if k in ('corner','fcorner') else 35
        if len(groups[k])<n:heapq.heappush(groups[k],row)
        elif row>groups[k][0]:heapq.heapreplace(groups[k],row)
targets=sorted({d for g in groups.values() for _,d in g})
Path('results/amplify_targets.txt').write_text(''.join(f'{d}\n' for d in targets))
