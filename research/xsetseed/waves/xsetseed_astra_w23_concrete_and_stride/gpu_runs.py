"""Interleaved native 5080 checks and uninstrumented CUDA-event timings."""
from pathlib import Path
import json,os,subprocess
here=Path(__file__).resolve().parent;build=here/'tmp'
env={**os.environ,'CUDA_CACHE_DISABLE':'1','OMP_NUM_THREADS':'4','TMPDIR':str(build)}
def run(method,bits,seed,verify,d):
    cmd=['./native_gpu',method,str(bits),str(seed),'256','48','1',str(verify),str(d)]
    p=subprocess.run(cmd,cwd=build,env=env,check=True,capture_output=True,text=True)
    return [json.loads(x) for x in p.stdout.splitlines()]
with (here/'gpu.jsonl').open('w') as f:
    for seed,d in [(2304,0),(2305,2),(2306,4)]:
        for method in ('V6635','U6635'):
            for row in run(method,25,seed,1,d):print(json.dumps(row),file=f,flush=True)
    for i,seed in enumerate([2304,2305,2306,2307,2308,2309,2310,2311]):
        for method in (('P6635','Q6635') if i%2==0 else ('Q6635','P6635')):
            for row in run(method,38,seed,0,0):print(json.dumps(row),file=f,flush=True)
