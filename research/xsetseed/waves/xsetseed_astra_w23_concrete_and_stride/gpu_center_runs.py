"""Compare the physical-displacement CUDA kernel with its two predecessors on identical native sections."""
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
BUILD = HERE/'tmp'
env = {**os.environ, 'CUDA_CACHE_DISABLE':'1', 'OMP_NUM_THREADS':'4', 'TMPDIR':str(BUILD)}

def run(method, bits, seed, verify, deficiency):
    cmd=['./native_gpu',method,str(bits),str(seed),'256','48','1',str(verify),str(deficiency)]
    result=subprocess.check_output(cmd, cwd=BUILD, env=env, text=True)
    return [json.loads(row) for row in result.splitlines()]

with (HERE/'gpu-center.jsonl').open('w') as f:
    for seed, deficiency in ((2304,0),(2305,2),(2306,4)):
        rows = run('Y6635',25,seed,1,deficiency)
        assert rows[-1]['verified']=='Y6635' and rows[0]['hits']==rows[-1]['hits']
        for row in rows:
            print(json.dumps(row),file=f,flush=True)
    methods=['P6635','Q6635','W6635']
    for i,seed in enumerate(range(2304,2313)):
        order=methods[i%3:]+methods[:i%3]
        for method in order:
            for row in run(method,38,seed,0,0):
                print(json.dumps(row),file=f,flush=True)
