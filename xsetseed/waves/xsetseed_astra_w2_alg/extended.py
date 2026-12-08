from concurrent.futures import ThreadPoolExecutor
import json,subprocess,sys
from common import DATA
def work(args):
    e,n,r,cap=args
    path=DATA/'extra'/f'{e}_{n}_0_{r}.json'
    if path.exists() and path.stat().st_size:return
    out=subprocess.run([sys.executable,'solvers.py',e,str(n),'0',str(r),str(cap)],timeout=cap+10,check=True,text=True,capture_output=True)
    path.write_text(out.stdout)
if __name__=='__main__':
    jobs=[('highs',n,r,cap) for n,cap in [(8,18),(10,60),(12,120)] for r in [2,1]]
    jobs.extend([(e,16,r,95) for e in ['cp-hybrid','cp-word'] for r in [2,1]])
    with ThreadPoolExecutor(3) as p:list(p.map(work,jobs))
