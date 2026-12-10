import csv
import os
import re
import subprocess
import sys
from pathlib import Path
from finalists import rows

def run(mode,worlds_seconds=60):
    best=max(rows(mode),key=lambda r:(int(r['size26']),int(r['best6'])))
    d=best['decoration']
    limits=[best[v+a] for v in ('min','max') for a in 'XYZ']
    base=1<<47;pilot=1<<33
    name='neighbors_'+mode
    def section(first,count,file,log):
        subprocess.run(['.build/neighbors',d,str(first),str(count),*limits,"single" if mode=="fossil" else "stacked"],stdout=file,stderr=log,check=True)
    raw=Path('.build')/(name+'.raw')
    with raw.open('wb') as fout,(Path('results')/(name+'.log')).open('w+') as log:
        section(base,pilot,fout,log)
        log.seek(0);elapsed=float(re.search(r'seconds=(\S+)',log.read()).group(1))
        # Round to a whole kernel slab. The pilot is part of the covered interval.
        count=max(1,int(pilot*worlds_seconds/elapsed/(1<<26)))*(1<<26)
        section(base+pilot,count,fout,log)
    if mode=='fossil':
        filtered=raw.with_suffix('.biomes')
        with raw.open() as src,filtered.open('w') as dst:
            subprocess.run(['.build/realize',d,mode,'filter'],stdin=src,stdout=dst,check=True)
        raw=filtered
    tsv=Path('.build')/(name+'.tsv')
    with raw.open() as src,tsv.open('w') as dst:
        subprocess.run(['.build/neighbors_score','edge'],stdin=src,stdout=dst,env={**os.environ,'OMP_NUM_THREADS':'6'},check=True)
    candidates=list(csv.DictReader(tsv.open(),delimiter='\t'))
    keys=['pure26','pure6','mixed26'] if mode=='pure' else ['mixed26']
    chosen={}
    for k in keys:
        ranked=sorted((r for r in candidates if int(r[k])>0),key=lambda r:int(r[k]),reverse=True)
        for r in ranked[:5]:chosen[r['world'],r['cx'],r['cz']]=r
    return [(r['decoration'],'neighbor_'+mode,r['world'],r['cx'],r['cz']) for r in chosen.values()]

if __name__=='__main__':
    seconds=float(sys.argv[1]) if len(sys.argv)>1 else 60
    mode=sys.argv[2] if len(sys.argv)>2 else 'pure'
    result=run(mode,seconds)
    with Path(f'results/neighbor_{mode}.tsv').open('w') as f:
        print('decoration','mode','world','cx','cz',sep='\t',file=f)
        for row in result:print(*row,sep='\t',file=f)
