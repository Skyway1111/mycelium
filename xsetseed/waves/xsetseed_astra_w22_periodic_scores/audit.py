"""Recheck frozen prices, class coverage, both iid bounds, and the sorted-list manifest."""
import argparse
from collections import Counter
import csv
from fractions import Fraction as Q
from itertools import product
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os
import subprocess
import sys
import numpy as np
from graph import canonical,classes,digit,orbit
from proofs import HERE,PRICE,literal


def prices():
    jobs=[]
    for f in sorted(HERE.glob('*prices*.csv')):
        name=f.stem
        if name.startswith('prices'):
            L=int(name[6:]);args=['proofs.py','--width',str(L)]
        else:
            kind,tail=name.split('-prices');L=int(tail);args=[kind+'.py',str(L)]
        tmp=HERE/'tmp'/('audit-'+f.name);jobs.append((f,tmp,args+['--output',str(tmp)]))
    def check(job):
        orig,tmp,args=job;subprocess.run([sys.executable,'-B',*args],cwd=HERE,env={**os.environ,'OPENBLAS_NUM_THREADS':'1'},check=True)
        def rows(path):return sorted(tuple(r.items()) for r in csv.DictReader(path.open()))
        a,b=rows(orig),rows(tmp);assert a==b,orig;return len(a)
    with ThreadPoolExecutor(max_workers=4) as pool:count=sum(pool.map(check,jobs))
    assert count==len(list((HERE/'scores').glob('*.npz')))
    print(count,'frozen score certificates, every tabulated gain and cut reproduced')


def coverage():
    pos={w:set() for w in range(7,11)};zero={w:set() for w in pos}
    for f in (HERE/'scores').glob('*.npz'):
        _,w,s,t=f.stem.split('-');w,s,t=map(int,(w,s,t))
        if w in pos:pos[w].update(orbit(w,s,t))
    for w in (7,8,9):pos[w].update(orbit(w,0,0))
    # A supported strong law restricts to every contiguous digit by projection.
    zclasses=[tuple(map(int,f.stem.split('-'))) for f in (HERE/'zero-laws').glob('*.npz')]
    zclasses.append((8,*canonical(8,digit('001',8),digit('010',8))[:2]))
    for L,s,t in zclasses:
        members=orbit(L,s,t)
        for w in (j for j in zero if j<=L):
            m=(1<<w)-1
            for v,u in members:
                for h in range(L-w+1):zero[w].add((v>>h&m,u>>h&m))
    for w in zero:
        for s,t in product(range(1<<w),repeat=2):
            mask=(1<<(w-1))-1;alts={digit('01',w-1),digit('10',w-1)}
            if ((s&mask) in (0,mask) and (t&mask) in alts) or ((t&mask) in (0,mask) and (s&mask) in alts):zero[w].add((s,t))
    with (HERE/'coverage.csv').open('w') as f:
        wr=csv.writer(f,lineterminator='\n');wr.writerow(['width','searched_classes','total_patterns','direct_positive_classes','direct_positive','positive_with_substrings','proved_zero','unclassified'])
        for w in pos:
            n=1<<w;codes=np.arange(n*n);x,y=codes//n,codes%n;good=np.zeros(n*n,bool)
            for k in range(7,w+1):
                v=np.zeros((1<<k,1<<k),bool);a,b=zip(*pos[k]);v[a,b]=True;mask=(1<<k)-1
                for h in range(w-k+1):good|=v[(x>>h)&mask,(y>>h)&mask]
            assert not any(good[a*n+b] for a,b in zero[w])
            dc={canonical(w,s,t)[:2] for s,t in pos[w]}
            trained={(int(r['s']),int(r['t'])) for r in csv.DictReader((HERE/f'scan{w}.csv').open())};assert trained==set(classes(w))
            wr.writerow([w,len(trained),n*n,len(dc),len(pos[w]),int(good.sum()),len(zero[w]),n*n-int(good.sum())-len(zero[w])])
    print((HERE/'coverage.csv').read_text(),end='')


def rates():
    a=list(map(int,(HERE/'renewal.csv').read_text().splitlines()[-1].split(',')));_,_,_,h,s,v,_,_,c=a
    w,z,N,W,_=map(int,(HERE/'ceiling.csv').read_text().strip().split(','));assert N==4**(2*w-1)
    gain=Q(62*v,25*h*s*PRICE);cut=Q(62*c,25*h*s*PRICE);upper=Q(62*W,25*N*z*PRICE)
    assert Q('0.000172943335631')<gain<=upper<Q('0.00032228') and cut<Q(1,50)
    print('quantity,exact_bits_per_T,decimal');print('gain_lower',gain,float(gain),sep=',');print('cut_upper',cut,float(cut),sep=',');print('catalog_ceiling',upper,float(upper),sep=',')


def models():
    paths=sorted((HERE/'tmp').glob('models-*.csv'));dest=HERE/'model-verification.csv'
    if paths:
        data=[]
        for p in paths:
            with p.open() as f:rd=csv.DictReader(f);fields=rd.fieldnames;data.extend(rd)
        with dest.open('w') as f:
            w=csv.DictWriter(f,fields,lineterminator='\n');w.writeheader();w.writerows(sorted(data,key=lambda r:(r['model'],int(r['L']),int(r['s']),int(r['t']),int(r['n']))))
    rows=list(csv.DictReader(dest.open()));keys=Counter((r['model'],int(r['L']),int(r['s']),int(r['t'])) for r in rows)
    frozen={(k,int(w),int(s),int(t)) for p in (HERE/'scores').glob('*.npz') for k,w,s,t in [p.stem.split('-')]}
    assert set(keys)==frozen and set(keys.values())=={2}
    for k in frozen:
        q=[r for r in rows if (r['model'],int(r['L']),int(r['s']),int(r['t']))==k]
        assert any(int(r['n'])==64 and int(r['oracle_bits'])<64 for r in q) and any(int(r['n'])==int(r['oracle_bits'])<=24 for r in q)
    for filename in ('model-verification.csv','verification.csv','folded-verification.csv','extra-verification.csv'):
        if (HERE/filename).exists():
            cases=list(csv.DictReader((HERE/filename).open()));print(filename,len(cases),sum(1<<int(v['oracle_bits']) for v in cases),sep=',')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('what',choices=('prices','coverage','rates','models'));o=p.parse_args();globals()[o.what]()
