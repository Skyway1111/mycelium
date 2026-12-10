"""Price each subset of the three cut-seven grid predicates and the known stride bits."""
from fractions import Fraction as Q
from itertools import permutations
from pathlib import Path
import csv
import math
import subprocess
from structural import HERE


def main():
    k=7
    phases=next(list(map(int,line.split()[2:])) for line in (HERE/'word-input.txt').read_text().splitlines() if line.startswith('7 32 '))
    keys=list(range(8));rows=[]
    for m in keys:
        triple=[phases[i*3:i*3+3] if m>>i&1 else [1,1,0] for i in range(3)]
        rows.append(' '.join(map(str,[k,*(v for t in triple for v in t)])))
    inp=HERE/'tmp'/'early-grid-input.txt';inp.write_text('\n'.join(rows)+'\n')
    ans=subprocess.check_output([HERE/'grid',inp],text=True);output=HERE/'early-grids.csv';output.write_text(ans)
    prob={}
    for mask,line in zip(keys,ans.splitlines(),strict=True):
        cut,_,den,num,both,_=map(int,line.split(','));assert cut==k
        prob[mask]=Q(num,den);prob[mask|8]=Q(both,den)
    best=None
    for order in permutations(range(4)):
        known=0;spent=Q(0);raw=Q(0)
        for j in order:
            spent+=prob[known]
            if j==3:raw=prob[known]
            known|=1<<j
        if best is None or (spent,raw,order)<best:best=(spent,raw,order)
    s,raw,order=best
    old=[r for r in csv.DictReader((HERE/'shared-work.csv').open()) if (r['k'],r['bins'])==('7','32')]
    base=HERE/'early-work.csv'
    plans=[]
    with base.open('w') as f:
        out=csv.writer(f,lineterminator='\n')
        out.writerow('shared mode gate_order mean_scalar_tests mean_raw_table_bytes candidate_checks unary work'.split())
        for r in old:
            c=int(r['shared']);post=Q(r['unary_builds']);ver=Q(r['joint_checks']);scalar=s*(1<<(64-c));cost=post+ver+scalar
            oldunits=Q(r['units']);bit=r['mode']=='bitset' and oldunits<=cost
            chosen='bitset' if bit else 'early';plans.append(chosen)
            out.writerow((c,chosen,' '.join(map(str,order)),0 if bit else scalar,0 if bit else 4*raw*(1<<(64-c)),ver,post,oldunits if bit else cost))
    (HERE/'early-plan.txt').write_text(' '.join(map(str,order))+'\n'+' '.join(str(int(p=='early')) for p in plans)+'\n')

if __name__=='__main__':main()
