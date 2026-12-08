"""Three-run reporter with a short physical displacement or a reflected low digit."""
import argparse
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile

HERE=Path(__file__).resolve().parent
W19=HERE.parent/'xsetseed_astra_w19_rectjoin'
sys.path.insert(0,str(W19))
import solve as w19
from check_reporter import grid
from lattice import lll,det
from solvers import Elim,shifts


def short_grid(n,g,k1,radius):
    seen,_=grid(n,g,k1)
    p=n-g;mod=1<<p;_,b=shifts(n)
    rays=[1];weights=[radius]
    for delta in range(b,n,b):
        h=max(0,p-delta);end=n-delta
        if h<end:
            rays.append((pow(k1,-1,mod)<<h)%mod);weights.append((1<<(end-h))-1)
    generators=[rays]+[[0]+[mod*int(i==j) for j in range(1,len(rays))] for i in range(1,len(rays))]
    reduced=lll([[x*w for x,w in zip(row,weights)] for row in generators])
    rows=[[x//w for x,w in zip(row,weights)] for row in reduced]
    assert abs(det(rows))==mod**(len(rays)-1)
    axes=[]
    for row in rows:
        assert all((row[0]*c-x)%mod==0 for c,x in zip(rays,row))
        radius_bound=min(mod//2,sum(abs(x)*w for x,w in zip(row,weights)))
        axes.append((abs(row[0])%mod,(radius_bound-1).bit_length()))
    return seen,axes


def plans(n,G,force=None):
    a,b=shifts(n);N=1<<n;m=n-a;d=min(G%N,(-G)%N)
    # Above a+h the smaller directed stride has only zero digits.
    h=max(0,d.bit_length()-a)
    if force is not None:
        g,c=force
    else:
        candidates=[]
        for g in range(max(0,a//4-1),min(b,n-2*b)+1):
            for c in range(1,min(n-g-2*b-h,m-a-h)+1):
                e=max(n-g,a+h+c+3*g,m-c+3*g)
                candidates.append((e,g,c))
        if not candidates or min(candidates)[0]>=n-Fraction(a,4):
            return a//4,h,0
        _,g,c=min(candidates)
    if c and (a+h+c>n or h+c>n-g-2*b and g!=0):raise ValueError('hidden carry digit')
    return g,h,c


def prepare(n,G,k1,g,h,c):
    seen,axes=grid(n,g,k1)
    if not c:return [(seen,axes,[])]
    a,_=shifts(n);d=min(G%(1<<n),(-G)%(1<<n));size=1<<c
    if (seen+1)&((1<<(h+c))-1) or d >= 1<<(a+h):raise ValueError('invalid reflected digit')
    # A lower input carry into bit h of the opposite raw limb supplies 0 or 1.
    offsets={(d>>h)-1+e for e in (range(2) if h else [0])}
    keys=[[[x] for x in range(size)], [sorted({(s-y)%size for s in offsets}) for y in range(size)]]
    s0,axes0=short_grid(n,g,k1,(1<<(a+h+c))+d)
    return [(s0,axes0,[]),(seen,axes,[([(h,c)],keys)])]


def native(n,g,bits,seed,kind,G,k1,k2,passes,rows=()):
    with NamedTemporaryFile(mode='w',dir=HERE) as case:
        print(n,g,bits,seed,kind,G,k1,k2,len(passes),file=case)
        for seen,axes,factors in passes:
            print(seen,len(axes),file=case)
            for axis in axes:print(*axis,file=case)
            print(len(factors),file=case)
            for spans,tables in factors:
                print(len(spans),*(z for pair in spans for z in pair),file=case)
                for table in tables:
                    for words in table:print(len(words),*words,file=case)
        for row in rows:print(*row,file=case)
        case.flush();output=subprocess.check_output([str(HERE/'physical'),case.name],text=True)
    return list(map(int,output.split())) if kind=='file' else output.strip()


def solve(spec,python=False):
    n=spec['n'];N=1<<n;G=spec['G']%N;k1=spec['K1']%N;k2=spec['K2']%N;rows=spec['rows']
    if n<8 or not (k1&k2&1) or len(rows)!=n or any(not (0<=l<N and 0<=r<N and t in (0,1)) for l,r,t in rows):raise ValueError('invalid instance')
    if len(Elim([l|r<<n for l,r,_ in rows]).pivots)!=n:raise ValueError('matrix lacks full rank')
    g,h,c=plans(n,G,spec.get('physical_cut'))
    passes=prepare(n,G,k1,g,h,c)
    if not python and n<=64 and g<=20 and h+c<=25 and (HERE/'physical').is_file():
        return native(n,g,n,0,'file',G,k1,k2,passes,rows)
    return sorted({u for p in passes for u in w19.prefix(n,k1,k2,G,rows,g,p)})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('instance',nargs='?',type=Path);p.add_argument('--python',action='store_true');args=p.parse_args()
    print(json.dumps(solve(json.loads(args.instance.read_text()) if args.instance else json.load(sys.stdin),args.python)))
