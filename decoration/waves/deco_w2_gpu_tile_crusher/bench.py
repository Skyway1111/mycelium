import csv
import itertools
import os
import random
import statistics
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
os.chdir(root)
os.environ['CUDA_CACHE_PATH'] = str(root/'build/jit')
def launch(method, dec, x, z, start, count, block=0):
    cmd = ['build/'+ (method if method in ('wave1','native') else 'solver'), dec,x,z,start,count]
    if method not in ('wave1','native'):
        cmd.append(method)
        if block: cmd.append(block)
    raw=subprocess.check_output(list(map(str,cmd)),text=True)
    seeds=sorted(int(s.split()[1]) for s in raw.splitlines() if s.startswith('seed '))
    return float(raw.split('ms ')[-1]),seeds

def forward(s,x,z):
    out=subprocess.check_output(list(map(str,['build/forward',s,x,z])),text=True)
    return int(out.split('decorationSeed = ')[1])%(1<<64)

def fixed(x,z):
    v=x|z
    return 4+(v&-v).bit_length() if v else 64

def actual_block(method, requested, x, z):
    if method=='native': return 512
    if method=='wave1':
        val=lambda a:(abs(a)&-abs(a)).bit_length()-1 if a else 64
        gap=val(z)-val(x)
        return 256 if fixed(x,z)<=6 and -8<gap<5 else 128
    if 'Cap' in method: return 256
    if 'Ext' in method: return int(method.split('x')[-1].split('u')[0])
    if any(word in method for word in ('Tile','Diag','Sparse','Strip')): return 128
    return requested

def run(name,cases,methods,reps,block=256):
    with open(f'logs/{name}.csv','w',buffering=1) as f:
        w=csv.writer(f); w.writerow('rep x z target method block first count ms Gs seeds'.split())
        for rep in range(reps):
            for x,z in cases:
                dec=forward(1000,x,z)
                order=methods.copy()
                if len(order)==3:
                    order=list(itertools.permutations(order))[rep%6]
                else: random.Random(123+rep).shuffle(order)
                for m in order:
                    fx=5 if m=='native' else fixed(x,z)
                    bits=64-fx
                    start=[0,0x1234567800000000>>(fx),((1<<bits)-(1<<36))][rep%3]
                    n=1<<36
                    method,_,bs=m.partition('/')
                    b=int(bs) if bs else block
                    dt,hits=launch(method,dec,x,z,start,n,b)
                    if start==0 and 1000 not in hits: raise RuntimeError((m,x,z,hits))
                    w.writerow([rep,x,z,dec,method,actual_block(method,b,x,z),start,n,dt,n/dt/1e6,' '.join(map(str,hits))])
                    print(rep,x,z,m,round(n/dt/1e6,2),flush=True)
if __name__=='__main__':
    run(sys.argv[1],[(5,7)],sys.argv[3:],int(sys.argv[2]))
