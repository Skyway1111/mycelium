from concurrent.futures import ThreadPoolExecutor,as_completed
import json,subprocess,sys
from pathlib import Path
jobs=[(int(n),int(t),float(cap)) for n,t,cap in zip(*[iter(sys.argv[2:])]*3)]
def run(job):
    n,t,cap=job
    return json.loads(subprocess.check_output([sys.executable,'experiment.py',str(n),str(t),'--cap',str(cap)],text=True))
with ThreadPoolExecutor(int(sys.argv[1])) as pool,Path('extended.jsonl').open('a',buffering=1) as out:
    for f in as_completed([pool.submit(run,j) for j in jobs]):print(json.dumps(f.result()),file=out)
