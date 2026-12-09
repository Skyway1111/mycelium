import csv
from pathlib import Path
import subprocess
import sys
import os
from terrain import table,save,generate,proof
from clean_proof import verify

def scans():
    subprocess.run(['make','-j4'],check=True)
    subprocess.run([sys.executable,'-B','geometry.py'],check=True)
    for r in table('results/scans.tsv'):
        start=r['uStart'];hit=Path(f'.build/hits-{start}.tsv')
        if not hit.exists():subprocess.run(['./run_shard.sh',start,r['compatibleWorlds'],r['mode']],check=True)
        scored=Path(f'.build/scores-{start}.tsv')
        if not scored.exists():
            tmp=scored.with_suffix('.tmp')
            with hit.open() as f,tmp.open('w') as out:
                subprocess.run(['.build/score'],stdin=f,stdout=out,env=dict(os.environ,OMP_NUM_THREADS='8'),check=True)
            tmp.replace(scored)
    from ledger import publish
    publish()

def finalists():
    rows=table('results/finalists.tsv')
    for stage in dict.fromkeys(r['stage'] for r in rows):
        selected=[{k:v for k,v in r.items() if k!='stage'} for r in rows if r['stage']==stage]
        save(f'.build/manifest-{stage}.tsv',selected);generate(stage,selected)
    from terrain import publish
    publish()

if __name__=='__main__':
    Path('.build').mkdir(exist_ok=True)
    if sys.argv[1:]==['scans']:scans()
    elif sys.argv[1:]==['finalists']:finalists()
    elif sys.argv[1:] in ([],['winners']):proof();verify()
    else:raise SystemExit('usage: python3 -B reproduce.py [winners|finalists|scans]')
