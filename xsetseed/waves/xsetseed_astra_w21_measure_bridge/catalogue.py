"""Combine a retained first-inverse grid with the published stride dictionaries."""
import argparse
import csv
import importlib.util
import json
import random
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
# Both campaigns have a module named solve. Keep each module's own dependencies.
module=importlib.util.spec_from_file_location('measure_reporter',HERE/'solve.py')
bridge=importlib.util.module_from_spec(module)
module.loader.exec_module(bridge)
sys.path.insert(0,str(HERE.parent/'xsetseed_astra_w20_universal_stride'))
import local
import physical
physical.HERE=HERE


def run(spec,family,span,salt,rows=()):
    n,k=spec['n'],spec['top']
    if spec['kind']!='first' or spec.get('factors'):
        raise ValueError("the catalogue adapter needs a top cut and catalogue factors")
    head,_,_,axes=bridge.compile_chart(spec)
    cap,erased=head[1],head[-2]
    seen=bridge.mask(cap)^erased
    a=(30*n+32)//64
    G=spec['G']&bridge.mask(n)
    factors=[]
    for f in spec['catalogue']:
        if f['kind'] not in ('seam','projected','midpoint','markers','signed') or f.get('mode','all')!='all':
            raise ValueError("a complete published stride factor is required")
        if any(pos<0 or w<=0 or pos+w>n-a or bridge.mask(pos+w)&~seen for pos,w in f['blocks']):
            raise ValueError("hidden factor support")
        factors.append(local.normalized_factor(G,a,f))
    bins=[(q,max(0,(bound-1).bit_length())) for q,bound in axes]
    return physical.native(n,k,span,salt,family,G,spec['K1'],spec['K2'],[(seen,bins,factors)],rows)


def audit(n,kind):
    rng=random.Random(2103071*n+len(kind))
    a,b=(30*n+32)//64,(27*n+32)//64
    k=3 if n==64 else max(1,(n-2*b)//2)
    w=n-2*b-k
    G=rng.getrandbits(n)
    item=dict(kind='projected',blocks=[[0,w]],k=min(w-1,1),reverse=bool(n%2))
    if kind in ('seam','midpoint'):
        G &= ~(bridge.mask(w)|(bridge.mask(w)<<a))
        item=(dict(kind='seam',blocks=[[0,w]],k=3,good=0,normalized=True) if kind=='seam'
              else dict(kind='midpoint',blocks=[[0,w]],threshold=7))
    N,B=1<<n,1<<b
    q,h=(3,1) if k>1 else (1,-1)
    E=rng.getrandbits(b)|1
    I=E*pow(q-B*h,-1,B*B)%(B*B) | (rng.getrandbits(n-2*b)<<(2*b))
    spec=dict(kind='first',n=n,K1=pow(I,-1,N),K2=rng.getrandbits(n)|1,G=G,top=k,relation=[q,h],catalogue=[item])
    span=n if n<64 else 19
    family=({'projected':'regular','seam':'singular','midpoint':'overlap'}[kind] if n==64
            else ('regular','overlap','singular')[n%3])
    raw=run(spec,family,span,n*4321).split(',')
    return [kind,n,family,1<<span,*raw[-4:]]


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('instance',nargs='?',type=Path)
    parser.add_argument('--widths',type=int,nargs='+',default=[*range(12,25),64])
    args=parser.parse_args()
    if args.instance:
        data=json.loads(args.instance.read_text())
        spec,t=data['chart'],data['target']
        n=spec['n']
        if len(data['rows'])!=n or not 0<=t<1<<n or any(len(row)!=2 or any(v<0 or v>>n for v in row) for row in data['rows']):
            raise ValueError("invalid binary observation")
        rows=[[*r,(t>>i)&1] for i,r in enumerate(data['rows'])]
        for u in run(spec,'file',n,0,rows):
            print(u)
    else:
        w=csv.writer(sys.stdout,lineterminator='\n')
        w.writerow(('factor','n','matrix','oracle_points','postings','probes','checks','answers'))
        for n in args.widths:
            for kind in (('projected','seam','midpoint') if n==64 else ('projected',)):
                w.writerow(audit(n,kind))
                sys.stdout.flush()
