"""Physical reporter for the 368 new typed prices, including file input and independent audits."""
from argparse import ArgumentParser
from functools import cache
from types import FunctionType
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv,json,os,sys
import numpy as np
from structural import HERE
from bulk_price import W22
import reporting,planner
from score_cases import verify

@cache
def initialize():
    local=HERE/'tmp'/'reporter';(local/'scores').mkdir(parents=True,exist_ok=True);(local/'tmp').mkdir(exist_ok=True)
    small=local/'scores'/'score-7-0-0.npz'
    if not small.exists():small.symlink_to(HERE/'score7.npz')
    binary=local/'tmp'/'native'
    if not binary.exists():
        if (W22/'tmp'/'native').exists():binary.symlink_to(W22/'tmp'/'native')
        else:
            from score_cases import main as build_and_check
            build_and_check();reporting.HERE=W22
    def localize(fn):return FunctionType(fn.__code__,{**fn.__globals__,'HERE':local},fn.__name__,fn.__defaults__)
    reporting.native=localize(reporting.native);verify.native=reporting.native
    old=reporting.model;small_model=cache(localize(old.__wrapped__));E=planner.offers().copy();keys=[]
    for L in range(7,13):
        for r in csv.DictReader((HERE/f'priced-{L}.csv').open()):
            key=(L,int(r['s']),int(r['t']));gain=int(r['new_gain'])
            if gain>int(r['old_gain']):E[key]=(gain,int(r['cut_ceiling']),'typed');keys.append(key)
    from iid_plan import choose
    planner.choose=reporting.choose=choose
    planner.offers=reporting.offers=lambda:E
    @cache
    def load(kind,L,s,t):
        if kind!='typed' or (L,s,t) not in keys:return old(kind,L,s,t)
        U,V,_,rec=(small_model if L==7 else old)('score',L,s,t)
        with np.load(HERE/'potentials'/f'{L}-{s}-{t}.npz') as f:p=[np.atleast_2d(f[k].astype(np.int64)) for k in ('u','v')]
        return U,V,p,rec
    reporting.model=load;return keys

def one(item):
    i,k,formal=item;keys=initialize();L,s,t=k
    # Whole small domains, or native-sized slices for the larger tables.
    n=2*L+1;bits=min(n,17);seed=234200+i;chart=('regular','singular','overlap','empty')[seed%4]
    if formal:
        n=64;bits=16
    line=verify.run(n,L,s,t,'typed',bits,seed,g=0,formal=formal)
    reporting.score_group.cache_clear();reporting.model.cache_clear()
    # Other references in the original loader hold large tuple arrays. Release after each model.
    for obj in reporting.model.__wrapped__.__closure__ or []:
        val=obj.cell_contents
        if callable(val) and hasattr(val,'cache_clear'):val.cache_clear()
    return [L,s,t,formal,*line.split(',')]

def main():
    p=ArgumentParser();p.add_argument('--instance',type=Path);p.add_argument('--workers',type=int,default=2);p.add_argument('--all',action='store_true');p.add_argument('--smoke',action='store_true');o=p.parse_args()
    keys=initialize()
    if o.instance:
        case=json.loads(o.instance.read_text());print(json.dumps(reporting.solve(case)));return
    if o.smoke:
        print(*one((0,keys[0],True)));return
    selected=keys if o.all else [next(k for k in keys if k[0]==L) for L in range(7,13)]
    tasks=[(i,k,False) for i,k in enumerate(selected)]
    tasks.extend((900+i,k,True) for i,k in enumerate([next(k for k in keys if k[0]==L) for L in range(7,13)]))
    out=HERE/'typed-cases.csv'
    with out.open('w') as f,ProcessPoolExecutor(o.workers) as pool:
        w=csv.writer(f,lineterminator='\n');w.writerow('L s t formal n cut oracle_bits chart passes postings probes lifts solutions'.split())
        for row in pool.map(one,tasks):w.writerow(row);f.flush()
if __name__=='__main__':main()
