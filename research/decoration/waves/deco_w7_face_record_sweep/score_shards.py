import os
import subprocess
import time
from pathlib import Path
os.environ['OMP_NUM_THREADS']='8'
while True:
    pending=sorted((f for f in Path('.build').glob('hits-*.tsv') if not f.with_name(f.name.replace('hits-', 'scores-')).exists()),key=lambda f:int(f.stem.split('-')[1]))
    for hit in pending:
        score=hit.with_name(hit.name.replace('hits-','scores-'));tmp=score.with_suffix('.tmp')
        with hit.open() as inp,tmp.open('w') as out:subprocess.run(['.build/score'],stdin=inp,stdout=out,check=True)
        tmp.replace(score)
    if Path('.build/scan.done').exists() and not pending:break
    time.sleep(1)
