import json
from pathlib import Path
import statistics
import subprocess
import time
from experiment import ROOT,bases,instance,pair
mask=(1<<64)-1
for trial in (0,1):
    rows,plant=instance(64,trial)
    word=pair(plant,64)
    rr,light=bases(64,trial)
    def table(rows):
        return '\n'.join(f'{r&mask} {r>>64} {(r&word).bit_count()&1}' for r in rows)
    base=plant&~((1<<22)-1)
    ref=sorted(map(int,subprocess.check_output([ROOT/'oracle'],input=f'64 0 {mask^((1<<22)-1)} {base}\n'+table(rows),text=True).split()))
    for basis,check_rows in [('raw',rows),('rref',rr),('light',light)]:
        inp=str(plant)+'\n'+table(check_rows)
        for first in (0,4,8):
            for bits,reps in [(22,1),(30,8)]:
                z=json.loads(subprocess.check_output([ROOT/'dense_gpu',str(bits),str(first),str(reps)],input=inp,text=True))
                assert plant in z['solutions'] and all(all((r&(word^pair(u,64))).bit_count()%2==0 for r in rows) for u in z['solutions'])
                if bits==22:assert sorted(z['solutions'])==ref
                print(json.dumps(dict(trial=trial,basis=basis,median_seeds_s=(1<<bits)*1000/statistics.median(z['ms']),**z)),flush=True)
