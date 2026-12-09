import argparse,csv,heapq
from pathlib import Path

excluded=set()

def ranked(patterns,counts,near=False):
    heaps={field:[] for field in counts}
    seq=0
    for pattern in patterns:
        for f in sorted(Path('.build').glob(pattern)):
            with f.open() as inp:
                for row in csv.DictReader(inp,delimiter='\t'):
                    if near and (abs(int(row['cx']))>256 or abs(int(row['cz']))>256):continue
                    seq+=1
                    for field,limit in counts.items():
                        value=int(row[field])
                        if not value:continue
                        heap=heaps[field]
                        if len(heap)==limit and value<heap[0][0][0]:continue
                        world=int(row['world'])
                        if world in excluded:continue
                        rank=(value,int(row['fossil']) if field=='mixed26' else 0,int(row['pure26']),int(row['pure6']),-world,seq)
                        if len(heap)<limit:heapq.heappush(heap,(rank,row))
                        elif rank>heap[0][0]:heapq.heapreplace(heap,(rank,row))
    best={}
    groups=[sorted(heap,reverse=True) for heap in heaps.values()]
    for i in range(max(map(len,groups),default=0)):
        for group in groups:
            if i<len(group):
                row=group[i][1]
                best[tuple(int(row[k]) for k in ('world','cx','cz'))]=row
    return best

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('prefix')
    p.add_argument('--early',action='store_true')
    p.add_argument('--max-regions',type=int)
    a=p.parse_args()
    with open('/home/Matthew/Downloads/diaveins2-results.txt','rb') as archive:
        excluded.update(((int(line.split(None,1)[0])+(1<<63))%(1<<64))-(1<<63) for line in archive)
    excluded.update([-6891848762888992262,1403213307165593138])
    counts=dict(pure26=6,pure6=5,mixed26=6) if a.early else dict(pure26=24,pure6=16,mixed26=16)
    groups=[ranked(['depth*.tsv','direct*.tsv','pilot.tsv'],counts),
            ranked(['depth*.tsv','direct*.tsv'],dict(pure26=12),near=True),
            ranked(['near[0-9]*.tsv','near-elite.tsv'],dict(pure26=6 if a.early else 14)),
            ranked(['single.tsv'],dict(pure26=4,pure6=3))]
    groups=[list(g.items()) for g in groups]
    selected={}
    for i in range(max(map(len,groups))):
        for group in groups:
            if i<len(group):
                region,r=group[i];selected[region]=r
    done=set()
    for f in Path('.build').glob('*.finished'):
        done.update(tuple(map(int,line.split()[:3])) for line in f.with_suffix('.in').read_text().splitlines())
    files=[open(f'.build/{a.prefix}.{i}.in','w') for i in range(3)]
    todo=[r for w,r in selected.items() if w not in done]
    if a.max_regions is not None:todo=todo[:max(0,a.max_regions-len(done))]
    for i,r in enumerate(todo):print(r['world'],r['cx'],r['cz'],file=files[i%len(files)])
    for f in files:f.close()
    print(f'{len(selected)} selected, {len(todo)} new worlds')
