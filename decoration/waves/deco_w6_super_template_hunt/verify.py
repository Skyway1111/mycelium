from concurrent.futures import ThreadPoolExecutor
import csv
import sys
import gzip
import itertools
import subprocess
from pathlib import Path

def table(path):
    with (gzip.open(path,'rt') if path.suffix=='.gz' else path.open()) as f:return list(csv.DictReader(f,delimiter='\t'))

def component(start,points,face=False):
    moves=[p for p in itertools.product((-1,0,1),repeat=3) if any(p) and (not face or sum(map(abs,p))==1)]
    seen={start};stack=[start]
    while stack:
        p=stack.pop()
        for v in moves:
            q=tuple(a+b for a,b in zip(p,v))
            if q in points and q not in seen:seen.add(q);stack.append(q)
    return seen

def verify():
    winners=table(Path('results/winners.tsv'))
    blocks=table(Path('results/winner_blocks.tsv.gz'))
    keys=list(dict.fromkeys((r['world'],r['cx'],r['cz']) for r in winners))
    cache=Path('.build/proof');cache.mkdir(exist_ok=True)
    def generate(key):
        prefix=cache/('_'.join(key));file=prefix.with_suffix('.blocks')
        if '--reuse' not in sys.argv or not file.exists():
            tmp=file.with_suffix('.tmp')
            with tmp.open('w') as dst:
                subprocess.run(['./replay.sh',*key,str(prefix.with_suffix('.trace'))],stdout=dst,check=True)
            tmp.replace(file)
        world={}
        for line in file.read_text().splitlines():
            w,x,z,_,xyz,biome,id,cx,cz=line.split('\t')
            assert (w,x,z)==key
            world[tuple(map(int,xyz.split(',')))]=(biome,id,cx,cz)
        return key,world
    with ThreadPoolExecutor(2) as pool:raw=dict(pool.map(generate,keys))
    with Path('results/replay_proof.tsv').open('w') as out:
        print('category','world','fresh26','fresh6','matchedBlockProvenance',sep='\t',file=out)
        for r in winners:
            key=(r['world'],r['cx'],r['cz']);source=raw[key]
            if r['scope']=='writer':source={p:v for p,v in source.items() if v[2:]==key[1:]}
            group=component(tuple(map(int,r['anchor26'].split(','))),source)
            core=component(tuple(map(int,r['anchor6'].split(','))),group,True)
            expected={(int(b['x']),int(b['y']),int(b['z'])):(b['biome'],b['featureId'],b['writerX'],b['writerZ'],b['inLargest6']=='1') for b in blocks if b['category']==r['category']}
            actual={p:(*source[p],p in core) for p in group}
            assert actual==expected,(r['category'],len(group),len(expected))
            print(r['category'],r['world'],len(group),len(core),len(actual),sep='\t',file=out)
    with Path('results/fossil_placements.tsv').open('w') as out:
        print('world','cx','cz','placement','biome','rotation','template',sep='\t',file=out)
        for key in keys:out.write((cache/('_'.join(key)+'.trace.fossils')).read_text())
if __name__=='__main__':verify()
