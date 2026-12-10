"""Full reduced domains, native affine sections and supplied-matrix entry points."""
import argparse
import csv
import json
import math
import random
import subprocess
import sys
import tempfile
from pathlib import Path

from solve import HERE, band, center, mask, run, short_multiple

CASES=('bands','signed-bands','joint','even-joint','zero','fib-lower','fib-upper','lane','constant','retained','joint-digits')
PROD=(0xbf58476d1ce4e5b9,0x94d049bb133111eb,0x9e3779b97f4a7c15)


def make(n,name):
    index=CASES.index(name)
    rng=random.Random(210307*n+index)
    a,b=(30*n+32)//64,(27*n+32)//64
    N,B=1<<n,1<<b
    I,J,G=rng.randrange(N)|1,rng.randrange(N)|1,rng.randrange(N)
    if name in ('bands','signed-bands'):
        high=n-b
        if n==64:
            top,s,t,w,d,A,C = ((6,47,3,1,1,1,1) if name=='bands' else (3,43,6,4,3,-5,3))
        elif name=='bands':
            top=1
            s=high
            t=max(1,(b-1)//3)
            w=1 if t<2 else min(t,2)
            d,A,C=1,1,1
        else:
            top=1
            s=high
            t=max(2,(b-1)//2)
            w=min(3,t,n-top-s-t)
            d=3 if w>=2 else 1
            A,C=(-3,1) if n%2 else (3,-3)
        if n==64:
            I=(1<<50)+3 if name=='bands' else (1<<63)+5
        elif n%3==0:
            I=(1<<(n-1))+3
        p=n-top-s
        J=(A+(C<<t))*pow(d,-1,1<<p)%(1<<p) | (rng.getrandbits(n-p)<<p)
        spec=dict(kind='bands',top=top,start=s,step=t,width=w,d=d,A=A,C=C)
    elif name in ('joint','even-joint','joint-digits'):
        r=(B//2+1) if name=='even-joint' else ((rng.randrange(B//2,B)|1) if n<64 else 103572793)
        P=short_multiple(r,b)
        if name=='even-joint':
            assert P==2 and center(P*r,B)==2
        v=(P & -P).bit_length()-1
        den=(rng.getrandbits(max(2,(n//3)-v))|1) << v
        mod=N>>v
        I=(P>>v)*pow(den>>v,-1,mod)%mod | (rng.getrandbits(v)<<(n-v))
        assert (I*den-P)%N==0
        upper=r
        if name=='joint-digits':
            bound=(math.isqrt(B-1)+1) >> v
            rm=B>>v
            for residue in range(-bound,bound+1):
                upper=(residue*pow(P>>v,-1,rm)%rm) | (rng.getrandbits(v)<<(b-v))
                if upper!=r and upper:
                    break
            assert upper!=r and upper
        J=r+(upper<<b) | (rng.getrandbits(n-2*b)<<(2*b))
        spec=dict(kind='joint',width=5 if n==64 else max(1,(n+8)//14),
                  max_P=P,max_e=max(abs(center(P*r,B)),abs(center(P*upper,B))),max_d=den)
    else:
        top=max(1,min(n-2*b-1,round(n/9)))
        if n==64:
            top=8 if name=='zero' else 4 if name!='constant' else 2
        visible=n-2*b-top
        w=min(visible,max(1,(n+5)//7))
        if name=='zero':
            # The promise can be longer than the part the anchor exposes.
            length=max(w,min(a,n-a,round(n/8)))
            G &= ~(mask(length)|(mask(length)<<a))
            I,J=pow(PROD[0],-1,N),pow(PROD[1],-1,N)
            cuts=[('zero',0,w,1)]
        elif name in ('fib-lower','fib-upper'):
            zero,other=(0,a) if name=='fib-lower' else (a,0)
            G &= ~(mask(w)<<zero | mask(w)<<other)
            alt=sum(1<<i for i in range((n+index)%2,w,2))
            G |= alt<<other
            cuts=[('fib',0,w,1)]
        elif name=='lane':
            G &= ~(mask(w)|(mask(w)<<a))
            digits=sum(((((i+4)//6)&1) if n==64 else ((i+1)//2&1))<<i for i in range(w))
            G |= digits<<a
            midpoint=w//2
            cuts=[('lane',0,midpoint,0),('lane',midpoint,w-midpoint,1)] if midpoint else [('lane',0,w,1)]
        elif name=='constant':
            pos=int(w>=3)
            G &= ~(band(pos,w-pos)|band(a+pos,w-pos))
            G |= band(a+pos,w-pos)
            cuts=[('constant',pos,w-pos,1)]
        else:
            cuts=[]
        spec=dict(kind='first',top=top,factors=cuts)
        if name!='zero':
            q,h=((5,3) if top>=3 else (3,1)) if n==64 else ((3 if top>=2 else 1),(-1 if n%2 else 1))
            E=(rng.getrandbits(b+max(0,top//2))|1)
            I=E*pow(q-B*h,-1,B*B)%(B*B) | (rng.getrandbits(n-2*b)<<(2*b))
            if name=='lane':
                spec.update(max_q=q,max_e=min(abs(E),abs(center(E,B*B))))
            else:
                spec['relation']=(q,h)
    return dict(spec,n=n,K1=pow(I,-1,N),K2=pow(J,-1,N),G=G)


def verify(n,name):
    i=CASES.index(name)
    spec=make(n,name)
    family=('shared','dense','singular','leftonly','dense')[(n+i)%5]
    target='uniform' if n<64 and (n+i)%3==0 else 'plant'
    holes=spec.get('top',0)+(2*spec['width'] if spec['kind'] in ('bands','joint') else 0)
    span=n if n<64 else max(18,2*holes)
    fields=run(spec,family=family,target=target,salt=7783*n+i,span=span).strip().split(',')
    return (name,n,family,target,1<<span,*fields)


def public():
    with tempfile.TemporaryDirectory(dir=HERE) as path:
        instance=Path(path)/'input.json'
        for name in CASES:
            n=12
            spec=make(n,name)
            target=1719
            rows=[(1<<i,0) for i in range(n)]
            a,b=(30*n+32)//64,(27*n+32)//64
            def mix(u):
                y=((u^(u>>a))*spec['K1'])&mask(n)
                return ((y^(y>>b))*spec['K2'])&mask(n)
            expected=[u for u in range(1<<n) if mix(u)==target]
            for table,t,answers,g in [(rows,target,expected,spec['G']),
                                      ([(1<<i,1<<i) for i in range(n)],0,list(range(1<<n)),0),
                                      ([(1<<i,1<<i) for i in range(n)],1,[],0)]:
                trial=dict(spec,G=g)
                if g==0:
                    trial.pop('factors',None)
                instance.write_text(json.dumps(dict(chart=trial,rows=table,target=t)))
                answer=subprocess.check_output([sys.executable,'-B',HERE/'solve.py',instance],text=True)
                assert list(map(int,answer.split()))==answers, name
        chart=make(12,'retained')
        chart['catalogue']=[dict(kind='projected',blocks=[[0,1]],k=0)]
        n=chart['n']
        rng=random.Random(21809)
        rows=[(1<<i,rng.getrandbits(n)) for i in range(n)]
        a,b=(30*n+32)//64,(27*n+32)//64
        def catalogue_mix(u):
            u &= mask(n)
            y=((u^(u>>a))*chart['K1'])&mask(n)
            return ((y^(y>>b))*chart['K2'])&mask(n)
        def observe(u):
            x,y=catalogue_mix(u),catalogue_mix(u+chart['G'])
            return sum((((x&l).bit_count()^(y&r).bit_count())&1)<<i for i,(l,r) in enumerate(rows))
        targets=[observe(0),observe(2921),123]
        for target in targets:
            instance.write_text(json.dumps(dict(chart=chart,rows=rows,target=target)))
            actual=subprocess.check_output([sys.executable,'-B',HERE/'catalogue.py',instance],text=True)
            assert list(map(int,actual.split()))==[u for u in range(1<<n) if observe(u)==target]
        print(f'{3*len(CASES)+len(targets)} supplied-matrix sorted lists matched')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--widths',type=int,nargs='+',default=[*range(12,25),64])
    parser.add_argument('--cases',choices=CASES,nargs='+',default=CASES)
    parser.add_argument('--public',action='store_true')
    args=parser.parse_args()
    if args.public:
        public()
    else:
        w=csv.writer(sys.stdout,lineterminator='\n')
        w.writerow(('chart','n','matrix','target','oracle_points','shared','postings','checks','answers'))
        for n in args.widths:
            for name in args.cases:
                w.writerow(verify(n,name))
                sys.stdout.flush()
