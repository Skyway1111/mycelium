"""Two aligned generator bands, using the existing exact affine-graph lattice join."""
import argparse
import csv
import os
from pathlib import Path
from random import Random
import subprocess
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / 'xsetseed_astra_w13_fullcube'
sys.path.insert(0, str(PRIOR))
import atlas


def chart(n, k2, h):
    if not 12<=n<=64:
        raise ValueError('This verification backend supports widths 12 through 64')
    if not k2 & 1 or not h & 1:
        raise ValueError('K2 and H must be odd')
    a, b = atlas.shifts(n)
    mod = 1 << (2*b)
    j = pow(k2, -1, 1 << n)
    r = (j*((1 << b)-h)+mod//2) % mod-mod//2
    q = h*h
    digits = [(0,-r*h),(b,-r)]
    choices = []
    for top in range(1,min(2,n-2*b)+1):
        s = n-2*b-top
        for length in range(1,min(b,a//2)+1):
            pos = atlas.band(s,length) | atlas.band(s+b,length) | atlas.band(n-top,top)
            middle,p = atlas.geometry(n,pos,digits)
            k,e = pos.bit_count(),middle.bit_count()
            if k <= n//2:
                work = (1 << (n-k)) + (1 << (n-a+e))
                choices.append((work,k,pos,middle,p))
    _,_,pos,middle,p = min(choices)
    assert p <= 2*b and (q*j-sum(c << t for t,c in digits)) % (1 << p) == 0
    return r, pos, q, digits, middle


def run(n, span, k1, k2, g, h, matrix, target, rows=''):
    r, pos, q, digits, middle = chart(n, k2, h)
    if q >= 1 << 31 or any(not -(1 << 31) <= c < 1 << 31 for _,c in digits):
        if matrix!='input':
            raise ValueError('The generator audit requires native single-digit coefficients')
        a,_=atlas.shifts(n)
        top=max(1,a//4)
        pos=atlas.band(n-top,top)
        q,digits=1,[(0,1)]
        middle,_=atlas.geometry(n,pos,digits)
        print('Using the universal top-band chart for this wide native certificate.',file=sys.stderr)
    phases = atlas.phases(n, k1, list(atlas.segments(middle)))
    data = f'{len(digits)}\n'+''.join(f'{t} {c}\n' for t,c in digits)+rows+phases
    proc = subprocess.run([str(HERE/'.atlas'), *map(str, [n,span,k1,k2,g,pos,q,matrix,target])],
                          input=data, text=True, stdout=None if matrix=='input' else subprocess.PIPE, check=True)
    if matrix == 'input':
        return
    row = next(csv.reader([proc.stdout]))
    assert int(row[3]) == middle.bit_count()
    return [h,r,matrix,target,*row]


def audit(widths):
    print('H,residual,matrix,target,n,span,k,e,precision,oracle_points,records,probes,checks,containments,hits',flush=True)
    for n in widths:
        rnd = Random(140270+n)
        a,b = atlas.shifts(n)
        for i,h in enumerate([1,-1,3]):
            bits = max(1,round([.108,.095,.053][i]*n))
            r = (rnd.getrandbits(bits) | 1 | (1 << (bits-1))) * (-1 if i==1 else 1)
            j = r * pow((1 << b)-h,-1,1 << (2*b)) % (1 << (2*b))
            j |= rnd.getrandbits(n-2*b) << (2*b)
            k2 = pow(j,-1,1 << n)
            k1 = rnd.getrandbits(n) | 1
            stride = rnd.getrandbits(n) if i!=1 else rnd.getrandbits(n-1) << 1
            matrix = ['dense','singular','shared'][i]
            k=chart(n,k2,h)[1].bit_count()
            if n<64:
                if n<=16 or i==n%2:
                    span=n
                elif i<2:
                    span=min(n,max(2*k,15))
                else:
                    span=max(k,11)
            else:
                span=max(2*k,18) if i<2 else max(k,12)
            target = 'uniform' if (n+i)%4==0 else 'plant'
            print(*run(n,span,k1,k2,stride,h,matrix,target), sep=',',flush=True)


def streams():
    n=12
    a,b=atlas.shifts(n)
    N=1 << n
    k1=0xb79
    print('H,residual,stride,target,oracle_points,hits')
    for h,r,stride in [(1,5,0x9b1),(-1,-3,0x974),(3,1,0),(65537,3,0x07f)]:
        j=r*pow((1 << b)-h,-1,1 << (2*b)) % (1 << (2*b))
        k2=pow(j|(1 << (n-1)),-1,N)
        def mix(u):
            v=u%(1 << n)
            y=k1*(v^(v >> a)) % N
            return k2*(y^(y >> b)) % N
        def right(x):
            return int(format(x,f'0{n}b')[::-1],2) if stride else x
        values=[mix(u)^right(mix(u+stride)) for u in range(N)]
        rows=''.join(f'{1 << i} {right(1 << i)}\n' for i in range(n))
        for t in sorted({values[87],1}):
            args=['solve',n,k1,k2,stride,h,t]
            p=subprocess.run([sys.executable,'-B',str(HERE/'chart.py'),*map(str,args)],
                             input=rows,text=True,capture_output=True,check=True)
            hits=sorted(map(int,p.stdout.split()))
            assert hits==[u for u,v in enumerate(values) if v==t]
            print(h,r,stride,t,N,len(hits),sep=',')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['build','audit','solve','streams'])
    p.add_argument('args', nargs='*', type=lambda s:int(s,0))
    v=p.parse_args()
    if v.command=='build':
        subprocess.run(['g++','-O3','-std=c++20','-march=native',str(PRIOR/'atlas.cpp'),'-o',str(HERE/'.atlas')],
                       check=True,env={**os.environ,'TMPDIR':str(HERE)})
    elif v.command=='streams':
        streams()
    elif v.command=='audit':
        audit(v.args or [*range(12,25),64])
    else:
        n,k1,k2,g,h,t=v.args
        lines=sys.stdin.read().split()
        if len(lines)!=2*n:
            raise ValueError('Supply n pairs of left and right row masks, least-significant row first')
        run(n,n,k1,k2,g,h,'input',t,' '.join(lines)+'\n')
