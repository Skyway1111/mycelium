from concurrent.futures import ThreadPoolExecutor
import os,subprocess,sys,time,json
from pathlib import Path
from common import DATA

def worker(engine):
    for n in range(10,21,2):
        for r in (2,1):
            for trial in (range(3) if engine in ('z3','bitwuzla') and n<=16 else [0]):
                path=DATA/f'{engine}_{n}_{trial}_{r}.json'
                if path.exists():continue
                cap=({'highs':12,'cp-word':20,'cp-hybrid':20}.get(engine, {10:10,12:10,14:22,16:50,18:100,20:180}[n]))
                try:
                    res=subprocess.run([sys.executable,'solvers.py',engine,str(n),str(trial),str(r),str(cap)],text=True,capture_output=True,timeout=cap+8)
                    if res.returncode:raise RuntimeError(res.stderr[-1500:])
                    v=json.loads(res.stdout)
                except (RuntimeError,subprocess.TimeoutExpired) as e:
                    v=dict(engine=engine,n=n,trial=trial,rounds=r,cap=cap,error=str(e),complete=False)
                path.write_text(json.dumps(v))
                print(path.name,v.get('status',v.get('error')),round(v.get('wall',0),2),flush=True)
if __name__=='__main__':
    with ThreadPoolExecutor(5) as pool:list(pool.map(worker,['cp-word','cp-hybrid','highs','bitwuzla','z3']))
