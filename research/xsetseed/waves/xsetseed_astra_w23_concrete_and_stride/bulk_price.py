"""Reprice direct score tables by integer endpoint potentials and retain strict improvements."""
from argparse import ArgumentParser
from contextlib import redirect_stdout
from io import StringIO
from concurrent.futures import ProcessPoolExecutor
import csv,json,sys
from fractions import Fraction as Q
import numpy as np
from structural import HERE
W22=HERE.parent/'xsetseed_astra_w22_periodic_scores';sys.path.insert(0,str(W22))
from typed import evaluate
from proofs import PRICE
from graph import orbit

def prior_catalogue():
    source=W22/'tmp'/'patterns.txt'
    if source.exists():return source.read_text()
    from planner import write
    stream=StringIO()
    with redirect_stdout(stream):write()
    return stream.getvalue()

def file(args):
    L,s,t,src,base,verify=args;out=HERE/'potentials'/f'{L}-{s}-{t}.npz'
    with np.load(src) as f:U,V=f['U'],f['V']
    if verify:
        with np.load(out) as f:rate,cut,u,v,h,E=evaluate(L,s,t,U,V,f['u'],f['v'],int(f['h']))
    else:rate,cut,u,v,h,E=evaluate(L,s,t,U,V)
    gain=int(rate*PRICE);changed=gain>base
    if changed and not verify:np.savez_compressed(out,u=u.astype(np.int32),v=v.astype(np.int32),h=int(h))
    if verify:assert changed
    return (L,s,t,len(orbit(L,s,t)),E,base,gain,(cut*PRICE).__ceil__(),str(rate),src.name)

def main():
    p=ArgumentParser();p.add_argument('widths',type=int,nargs='+');p.add_argument('--workers',type=int,default=3);p.add_argument('--verify',action='store_true');p.add_argument('--limit',type=int);o=p.parse_args()
    (HERE/'potentials').mkdir(exist_ok=True);prior={}
    for spec in prior_catalogue().splitlines():
        L,s,t,g,c=map(int,spec.split());prior[L,s,t]=g
    for L in o.widths:
        jobs=[];paths=sorted((W22/'scores').glob(f'score-{L}-*.npz')) if L!=7 else [HERE/'score7.npz']
        if o.limit:paths=paths[:o.limit]
        for src in paths:
            s,t=(0,0) if L==7 else map(int,src.stem.split('-')[2:]);base=prior.get((L,s,t),0)
            if o.verify and not (HERE/'potentials'/f'{L}-{s}-{t}.npz').exists():continue
            jobs.append((L,s,t,src,base,o.verify))
        dest=HERE/(('verified' if o.verify else 'priced')+f'-{L}.csv')
        with dest.open('w') as f,ProcessPoolExecutor(o.workers) as pool:
            w=csv.writer(f,lineterminator='\n');w.writerow('width s t multiplicity edges old_gain new_gain cut_ceiling rational_gain source'.split())
            for row in pool.map(file,jobs):
                w.writerow(row);f.flush()
        print(L,len(jobs),flush=True)
if __name__=='__main__':main()
