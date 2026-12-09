import csv
import subprocess
from collections import Counter
from pathlib import Path
from terrain import save,table

def verify():
    winners=table('results/winners.tsv')
    centers=sorted({tuple(int(r[k]) for k in ('world','replayCX','replayCZ')) for r in winners})
    raw=Path('.build/clean.blocks')
    with raw.open('w') as out,Path('logs/agent-free.log').open('w') as log:
        inp=''.join(' '.join(map(str,k))+'\n' for k in centers)
        subprocess.run(['./replay.sh','--plain'],text=True,input=inp,stdout=out,stderr=log,check=True)
    with raw.open() as f:plain=set(tuple(r) for r in csv.reader(f,delimiter='\t'))
    with Path('.build/proof.blocks').open() as f:observed=set(tuple(r[:6]) for r in csv.reader(f,delimiter='\t'))
    assert all(len(r)==6 for r in plain) and plain==observed
    counts=Counter(tuple(map(int,r[:3])) for r in plain)
    save('results/agent_free.tsv',[dict(world=w,replayCX=x,replayCZ=z,identicalRegionDiamonds=counts[w,x,z]) for w,x,z in centers])
if __name__=='__main__':verify()
