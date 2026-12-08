import os,subprocess,sys,json
from concurrent.futures import ThreadPoolExecutor
from common import DATA

def job(j):
    n,f,s,kind,deg,pol,delta=j
    name=f'alg_{n}_{f}_{s}_{kind}_{delta}';path=DATA/(name+'.json')
    if path.exists():return
    args=[str(x) for x in j]
    try:
        p=subprocess.run([sys.executable,'algebra.py',*args],text=True,capture_output=True,timeout=55,check=True)
        rec=json.loads(p.stdout)
    except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as e:
        rec=dict(error=str(e),detail=str(e.stderr)[-1200:],case=j)
    path.write_text(json.dumps(rec))
    print(name,rec.get('status'),rec.get('error'),flush=True)
if __name__=='__main__':
    jobs=[]
    for n in [*range(8,19),20]:
        for d in [0,1]:
            jobs.append((n,n,0,'whole',1 if n<=12 else -1,1,d))
    for kind in ['high','low','first-high','carry-free','graph','random']:
        for f in [8,10,12]:
            for s in range(8 if f==12 and kind=='high' else 3):
                jobs.append((64,f,s,kind,2,int(s==0),0))
    for f in [14,16,18]:
        jobs.append((64,f,0,'high',-1,0,0))
    with ThreadPoolExecutor(3) as pool:list(pool.map(job,jobs))
