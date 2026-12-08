"""The unit-numerator attaining chart, using the campaign's fixed-dimensional reciprocal grid."""
import argparse
import os
from pathlib import Path
from random import Random
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
WAVES=HERE.parent
sys.path.insert(0,str(WAVES/'xsetseed_astra_w19_jointbridge'))
import bridge


def build(path):
    bridge.HERE=Path(path)
    env=dict(os.environ,TMPDIR=str(path))
    for name,wave,source,flags in [
            ('.bridge','xsetseed_astra_w19_jointbridge','bridge.cpp',[]),
            ('.lattice','xsetseed_astra_w18_universal_lll','lattice.cpp',['-lgmpxx','-lgmp'])]:
        subprocess.run(['c++','-std=c++20','-O3',str(WAVES/wave/source),*flags,'-o',str(path/name)],
                       env=env,check=True)


def chart(n,k1,k2,G,k,s,u):
    side=dict(top=k,bands=[[s,u]])
    return bridge.compile_chart(dict(n=n,K1=k1,K2=k2,G=G,kind='scalar',A=1,d=1,sides=[side,side]))


def public(spec):
    with tempfile.TemporaryDirectory(dir=HERE) as work:
        build(Path(work))
        grid=chart(*(spec[key] for key in ('n','K1','K2','G','k','s','u')))
        return list(map(int,grid.run('input',spec['target'],rows=spec['rows']).split()))


def check(n):
    rng=Random(5663*n)
    b=(27*n+32)//64
    k=max(1,n//12)
    c=n-k
    s=min(c-2,max(n-b,2*b-1))
    u=min(c-s,3)
    assert s < 2*b < s+u or n<20
    J=1|(rng.getrandbits(n-(c-s))<<(c-s))
    grid=chart(n,rng.getrandbits(n)|1,pow(J,-1,1<<n),rng.getrandbits(n),k,s,u)
    active=None
    size=n
    if n==64:
        active=[]
        size=19
        for raw in grid.holes:
            while raw.bit_count()<size:
                raw |= 1<<rng.randrange(n)
            active.append(raw)
    family=('dense','singular','shared','leftonly')[n%4]
    raw=grid.run(family,'plant' if n%4!=3 else 'uniform',salt=n*23,active=active)
    _,dimension,_,_,_,_,_,checks,answers=map(int,raw.split(','))
    assert dimension==size
    print(n,1<<size,answers,checks,sep=',',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--widths',nargs='+',type=int,default=[*range(12,25),64])
    args=ap.parse_args()
    with tempfile.TemporaryDirectory(dir=HERE) as work:
        build(Path(work))
        print('n,oracle_points,answers,full_checks')
        for n in args.widths:
            check(n)
