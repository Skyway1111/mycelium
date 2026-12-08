from argparse import ArgumentParser
import numpy as np
from periodic_proof import HERE,weak
from square_profile import search

if __name__=='__main__':
    o=ArgumentParser();o.add_argument('L',type=int);o.add_argument('a');o.add_argument('b');o.add_argument('--steps',type=int,default=80);o.add_argument('--shared',type=int);p=o.parse_args();L,a,b=p.L,p.a,p.b
    key=HERE/f'weak-{L}-{a}-{b}.npz'
    with np.load(key) as f:data=dict(f)
    U=data['U'].astype('int64');n=len(U)
    from integer_spectrum import square
    C=square(U);rows={}
    if 'profile_sizes' in data:rows=dict(zip(data['profile_sizes'],data['penalties']))
    if p.shared:
        _,v=search(C,p.shared,p.steps)
        data['shared_penalties']=np.stack([*data.get('shared_penalties',[]),v])
        np.savez_compressed(key,**data)
    failed=weak(L,a,b)[-1]
    for k in sorted({min(i,n-i) for pair in failed for i in pair}) if not p.shared else []:
        if not k:continue
        _,v=search(C,k,p.steps);rows[k]=v
    if rows:
        data.update(profile_sizes=np.array(sorted(rows)),penalties=np.stack([rows[k] for k in sorted(rows)]))
        np.savez_compressed(key,**data)
    z=weak(L,a,b);print(*z[:-1],z[-1][:4],flush=True)
