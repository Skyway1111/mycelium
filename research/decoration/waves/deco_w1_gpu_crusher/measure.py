import csv
import os
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
os.environ['CUDA_CACHE_PATH'] = str(ROOT/'build/jit')
DEC = 5504131388542975368
def launch(method, dec, x, z, start, n, block):
    if method.startswith('ref'):
        cmd = ['build/refbench'+method[3:],dec,x,z,start,n]
    else:
        cmd = ['build/solver',dec,x,z,start,n,method]
        if block: cmd.append(block)
    raw = subprocess.check_output(list(map(str,cmd)), text=True)
    hits = sorted(int(line.split()[1]) for line in raw.splitlines() if line.startswith('seed '))
    ms = float(raw.split('ms ')[-1])
    return ms,hits

def record(filename,jobs):
    with open('logs/'+filename+'.csv','w') as stream:
        w=csv.writer(stream)
        w.writerow('rep method block dec x z prefix_start candidates ms checked_Gs hits'.split())
        for rep,method,block,dec,x,z,start,n in jobs:
            ms,hits=launch(method,dec,x,z,start,n,block)
            if x==5 and z==7 and dec==DEC and start==0 and n>31: assert 1000 in hits,(method,hits)
            rate=n/ms/1e6
            w.writerow([rep,method,block,dec,x,z,start,n,ms,round(rate,6),' '.join(map(str,hits))])
            stream.flush()
            print(f'{rep} {method:14} {block} {rate:.3f}',flush=True)
if __name__=='__main__':
    name=sys.argv[1]
    opts=[t.split('/') for t in sys.argv[4:]]
    jobs=[]
    for r in range(int(sys.argv[3])):
        cases=opts.copy()
        if len(cases)>4: random.Random(r+123).shuffle(cases)
        elif r%2: cases.reverse()
        for case in cases:
            m=case[0]; b=int(case[1]) if len(case)>1 else 128
            start=0 if name.startswith('sweep') else [0,0x12345678800000,0x7ffffe000000000][r%3]
            jobs.append((r,m,b,DEC,5,7,start,1<<int(sys.argv[2])))
    record(name,jobs)
