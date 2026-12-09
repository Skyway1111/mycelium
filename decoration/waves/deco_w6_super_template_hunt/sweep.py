import argparse
import concurrent.futures
import os
from pathlib import Path
import subprocess

B=Path('.build');R=Path('results')
def score(mode, stem):
    final=B/(stem+'.tsv')
    if final.exists():return
    tmp=final.with_suffix('.tsv.tmp')
    with (B/(stem+'.bin')).open('rb') as src,tmp.open('wb') as dst:
        subprocess.run([B/'score',mode],stdin=src,stdout=dst,env={**os.environ,'OMP_NUM_THREADS':'5'},check=True)
    tmp.replace(final)

def scan(mode,i):
    name=f'{mode}{i:02}'; final=B/(name+'.bin')
    if not final.exists():
        start=((1 if mode=='pure' else 3)<<50)+(i<<40)
        tmp=final.with_suffix('.bin.tmp')
        with tmp.open('wb') as dst,(R/(name+'.log')).open('w') as log:
            subprocess.run([B/(mode+'_super_miner'),str(start),str(1<<40),'focused' if i<(9 if mode=='pure' else 8) else 'broad'],stdout=dst,stderr=log,check=True)
        tmp.replace(final)
    return name

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--extension',action='store_true')
    args=ap.parse_args()
    pure=iter(range(50 if args.extension else 0,137))
    fossil=iter(range(30 if args.extension else 0,55))
    from itertools import zip_longest
    queue=[]
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        for p,f in zip_longest(pure,fossil):
            for mode,i in [('pure',p),('fossil',f)]:
                if i is not None:
                    stem=scan(mode,i)
                    queue.append(pool.submit(score,mode,stem))
            while queue and queue[0].done():queue.pop(0).result()
        for job in queue:job.result()
