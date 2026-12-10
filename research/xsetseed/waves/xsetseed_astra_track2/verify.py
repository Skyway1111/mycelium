"""Cross-check stored results and the interval and lifting certificates."""
import json,math,subprocess
from pathlib import Path
import numpy as np
from model import G,K1,K2,pair,pivots,project
from conditioned import Conditional
root=Path(__file__).resolve().parent
def load(name):return json.loads((root/name).read_text())
def lines(name):return [json.loads(l) for l in (root/name).read_text().splitlines()]
for n in (12,16,20,24):
    m=load(f'modular{n}.json');v=np.load(root/f'distribution{n}.npz')['dy']
    assert m['hist']==np.array(np.unique(v[v>0],return_counts=True)).T.tolist()
    assert m['max_frequency']==v[(m['mode_D']*K1)%len(v)] and int(v.sum())==1<<n
    assert sorted(lines('lift.jsonl')[[12,16,20,24].index(n)]['solutions'])==load(f'distribution{n}.json')['answers']
mod=load('modular64.json');N=1<<64
assert sum(mod['log_bins'])==mod['support'] and Conditional(64,(K1*mod['mode_D'])%(1<<64)).mass==mod['max_frequency']
blocks=[list(map(int,l.split())) for l in (root/'modular64.progress').read_text().splitlines()]
assert sum(b[3] for b in blocks)==mod['support']
full=[b[0]<<30 for b in blocks if b[3]==1<<30]
assert 0x9e3779b900000000 in full and 0x9e3779bac0000000 in full
p,q=626601079,838328728;e=abs(q*K1-p*N)
assert math.gcd(p,q)==1 and e==1682898648 and N+2*q*e<2*q*((1<<38)-2)
L=(1<<36)-3;W=(1<<39)-4
assert ((L+q-1)//q)*(1+(W+2*e)*q//N)==2132
for name in ('raw_inverse64.jsonl','modular_inverse64.jsonl'):
    for x in lines(name):
        assert x['complete'] and len(x['seeds'])==len(set(x['seeds']))
        for u in x['seeds']:
            y,z,w,h,xl,xh=pair(u,64);assert (h-w)%N==x['R']
for record in load('observation_answers.json'):
    n=record['n'];m=(1<<n)-1;a=(31*n+32)//64;spec=load(f'observation{n}.json')
    rows=[int(s,0) for s in spec['rows']];l=[z&m for z in rows];h=[z>>n for z in rows]
    assert len(pivots(l))==len(pivots(h))==n and len(pivots([a^b for a,b in zip(l,h)]))==1
    for u in record['u']:
        x,y=pair(u,n)[-2:];assert project((x^(x>>a))|((y^(y>>a))<<n),rows)==int(spec['target'],0)
for row in (root/'sparse6_verified.txt').read_text().splitlines():
    b,d,num,h,u=map(int,row.split());assert Conditional(64,d).mass==num
    if h:
        y,z,*_=pair(u,64);assert y^z==b
atoms=lines('mask_atoms.jsonl');assert len(atoms)==2048 and all(x['complete'] for x in atoms)
assert all(x['freq']>0 for x in atoms[1::2])
print('Verified transfer histograms, grid bounds, stored inverse results, full-rank instances, sparse XOR atoms, and sample completeness.')
