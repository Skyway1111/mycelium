import heapq
import itertools
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

build = Path('.build')
def ranked(files):
    groups = defaultdict(list)
    for path in files:
        for line in open(path):
            name, score, d, w, cx, cz, x, y, z, mask, chunks, origins = line.split()
            item = (int(score), int(d), int(w), int(cx), int(cz), line)
            key = (name, chunks == '1', origins)
            limit = 24000 if name == 'corner' else 5000 if name in ('fcorner','mixed','fourMixed') else 200
            group = groups[key]
            if len(group)<limit: heapq.heappush(group,item)
            elif item>group[0]: heapq.heapreplace(group,item)
    return {k:sorted(v,reverse=True) for k,v in groups.items()}

def select(groups, mode):
    proposals = []
    for (name,single,origins),rows in groups.items():
        if name in ('corner','fcorner'):continue
        if name in ('mixed','fourMixed','richMixed'):
            filtered=subprocess.run(['.build/biome_filter'],input=''.join(r[-1] for r in rows),
                                    stdout=subprocess.PIPE,text=True,check=True).stdout.splitlines(True)
            allowed=set(filtered)
            rows=[r for r in rows if r[-1] in allowed]
        count = 5 if name in ('pure','mixed','four','fourMixed') else 2
        proposals.extend(r[-1] for r in rows[:count])
    (build/(mode+'.proposals')).write_text(''.join(dict.fromkeys(proposals)))
    worlds=list(dict.fromkeys((s.split()[3],s.split()[4],s.split()[5]) for s in proposals))
    (build/(mode+'.worlds')).write_text(''.join(' '.join(w)+'\n' for w in worlds))

if __name__=='__main__':
    mode,*paths=sys.argv[1:]
    groups=ranked(paths)
    if mode=='origin':
        def top(name):
            return sorted(itertools.chain.from_iterable(v for (k,_,_),v in groups.items() if k==name),reverse=True)
        targets=list(dict.fromkeys(r[1] for r in top('corner')[:22500]+top('fcorner')[:4000]))
        Path('results/corner_targets.txt').write_text(''.join(f'{d}\n' for d in targets))
        with (build/'corner.worlds').open('w') as f:
            for d in targets:print(d,d,0,0,file=f)
        targets.extend(r[1] for r in top('mixed')[:300])
        targets.extend(r[1] for r in top('pure')[:100])
        Path('results/lattice_targets.txt').write_text(''.join(f'{d}\n' for d in dict.fromkeys(targets)))
        with (build/'origin-single.tsv').open('w') as f:
            for name in ('pure','four','mixed','fourMixed'):
                for r in top(name)[:100]:f.write(r[-1])
    select(groups,mode)
