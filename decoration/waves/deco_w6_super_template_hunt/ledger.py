import csv
import itertools
import os
import struct
import subprocess
import sys
import re
from pathlib import Path
from finalists import rows

def save(path,records):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=records[0].keys(),delimiter='\t',lineterminator='\n')
        w.writeheader();w.writerows(records)

def enrich(mode,entries):
    sys.path.insert(0,str(Path('../deco_w4_mega_diamond_vein').resolve()))
    from measure import components,directions,face
    payload=b''.join(struct.pack('<q',int(r['decoration'])) for r in entries)
    out=subprocess.check_output(['.build/score',mode,'blocks'],input=payload,env={**os.environ,'OMP_NUM_THREADS':'4'})
    rows=(line.split() for line in out.splitlines())
    for entry,(key,group) in zip(entries,itertools.groupby(rows,lambda r:r[0]),strict=True):
        assert int(key)==int(entry['decoration'])
        points={tuple(map(int,r[1:4])):int(r[4]) for r in group}
        relevant=[g for g in components(points,directions) if any(points[p]!=1 for p in g) and any(points[p]==1 for p in g)==(mode=='fossil')]
        def matches(g):
            return len(g)==int(entry['size26']) and all(min(p[i] for p in g)==int(entry['min'+a]) and max(p[i] for p in g)==int(entry['max'+a]) for i,a in enumerate('XYZ'))
        target=next(g for g in relevant if matches(g))
        entry['faceWithin26']=max(map(len,components(target,face)))
        entry['fossilOverlayTotal']=sum(value==1 for value in points.values())
        entry['occupiedChunks']=len({(p[0]//16,p[2]//16) for p in target})
        entry['best6']=max(len(f) for g in relevant for f in components(g,face))
        assert sum(points[p]==1 for p in target)==int(entry['fossil26'])
    return entries

def ledger():
    records=[];totals=[];scores=[]
    for mode,count,base in [('pure',137,1<<50),('fossil',55,3<<50)]:
        group=[];previous=base
        for i in range(count):
            name=f'{mode}{i:02}';path=Path('results')/(name+'.log')
            if not path.exists():path=Path('.build')/(name+'.log')
            fields=dict(re.findall(r'(\w+)=([^\s]+)',path.read_text()))
            start,n,refined,hits=map(int,[fields[k] for k in ('start','seeds','refined','candidates')])
            assert start==previous and n==1<<40 and (Path('.build')/(name+'.bin')).stat().st_size==hits*8
            previous=start+n
            group.append(dict(mode=mode,shard=i,uStart=start,uEndExclusive=previous,distinctSeeds=n,
                filter='focused' if i<(9 if mode=='pure' else 8) else 'broad',refined=refined,cpuScored=hits,seconds=fields['seconds'],billionPerSecond=fields['billion_per_second']))
        records+=group
        n=sum(x['distinctSeeds'] for x in group);t=sum(float(x['seconds']) for x in group)
        totals.append(dict(mode=mode,distinctSeeds=n,cpuScored=sum(x['cpuScored'] for x in group),seconds=f'{t:.6f}',billionPerSecond=f'{n/t/1e9:.6f}'))
        scores+=sorted(enrich(mode,rows(mode)),key=lambda r:(-int(r['size26']),-int(r['best6']),int(r['decoration'])))
    assert len(scores)==len({(r['mode'],r['decoration']) for r in scores})
    # Both primary u intervals stay inside separate, aligned 2^48 superintervals.
    # XOR preserves those high prefixes. Subtracting a feature salt can only borrow one prefix.
    prefixes=[{((base>>48)^0x6a09)-j for j in (0,1)} for base in (1<<50,3<<50)]
    assert prefixes[0].isdisjoint(prefixes[1])
    save(Path('results/scans.tsv'),records);save(Path('results/totals.tsv'),totals);save(Path('results/templates.tsv'),scores)

if __name__=='__main__':ledger()
