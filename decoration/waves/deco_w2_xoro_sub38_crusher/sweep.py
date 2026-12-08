"""Partition a complete output pair over disjoint transcripts and undo prefix duplication."""
import argparse
import concurrent.futures
import os
import random
import subprocess
import time
from circuit import HERE
from model import trace

def subtree(task):
    a,b,k,p=task
    cmd=[str(HERE/os.environ.get('XORO_BINARY','xoro2_solver')),'slice',str(a),str(b),str(k),str(p)]
    lines=subprocess.check_output(cmd,text=True).splitlines()
    return [int(x) for x in lines[-1].split()[1:]],lines[:-1]

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--seed',type=int,default=804223)
    ap.add_argument('--workers',type=int,default=8)
    ap.add_argument('--pins',type=int,default=10)
    ap.add_argument('--shards',type=int)
    args=ap.parse_args()
    rng=random.Random(args.seed);plant=(rng.getrandbits(64),rng.getrandbits(64))
    a,b=(r['out'] for r in trace(*plant,2))
    k=args.pins;total=1<<k
    print('plant',*map(hex,plant),'outputs',hex(a),hex(b),'workers',args.workers,'pins',k,flush=True)
    start=time.monotonic();counts=None;sol=[]
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        jobs=[pool.submit(subtree,(a,b,k,p)) for p in range(args.shards or total)]
        for i,f in enumerate(concurrent.futures.as_completed(jobs),1):
            c,found=f.result()
            counts=c if counts is None else [a+b for a,b in zip(c,counts)]
            sol+=found
            if i%32==0:print('shards',i,'seconds',time.monotonic()-start,flush=True)
    if args.shards is None:
        for d in range(k):
            assert counts[d]%(1<<(k-d))==0
            counts[d]>>=k-d
        recovered={tuple(int(v,16) for v in line.split()) for line in sol}
        assert plant in recovered and len(recovered)==len(sol)
        print('solutions',len(sol),*sol,sep='\n')
        print('counts',*counts)
        print('exact_nodes',sum(counts),'wall_seconds',time.monotonic()-start)
    else:print('pilot_shards',args.shards,'logical_nodes_including_repeated_prefix',sum(counts),'wall_seconds',time.monotonic()-start)
