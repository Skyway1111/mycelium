"""Ordered fractional rectangle LP, including partitions by nonlinear Gray fibers."""
from argparse import ArgumentParser
from itertools import product
import json
import numpy as np
from scipy.sparse import csc_matrix
from scipy.optimize import linprog
from literal_search import generate,HERE
from graph import relation


def solve(L,quick=False):
    n=1<<L;A=relation(L,0,0);x,y=np.where(A);seed=generate(L,'basic')[2];keys=set(seed)|{(b,a) for a,b in seed}
    v=np.arange(n);gray=v^(v>>1);val=np.array([int(i&-i).bit_length()-1 if i else L-1 for i in range(n)])
    def bits(z):return np.packbits(z).tobytes()
    for mask in range(n):
        for p in ((gray&mask),(v&mask)):
            if mask.bit_count()<L-3:continue
            for g in np.unique(p):
                rows=p==g;near=np.any(A[rows],0);closed=~(A[:,~near].any(1));k=bits(closed),bits(near);keys.update((k,k[::-1]))
    keys=sorted(keys);rows=[];ind=[0];sizes=[]
    for a,b in keys:
        u,v=[np.unpackbits(np.frombuffer(k,dtype=np.uint8)).astype(bool) for k in (a,b)];ids=np.flatnonzero(u[x]&v[y]);rows.append(ids);ind.append(ind[-1]+len(ids));sizes.append((sum(map(int,u)),sum(map(int,v))))
    ids=np.concatenate(rows);M=csc_matrix((np.ones(len(ids)),ids,np.array(ind)),shape=(len(x),len(keys))); sizes=np.array(sizes);a,b=sizes.T/n;c=a*b
    print('dictionary',L,len(keys),M.nnz,flush=True);best=1
    for pa,pb in ((.8,.12),(1.2,.15),(1.2,.28),(.8,.3),(.5,.25),(.25,.075),(.8,.5),(1.4,.5),(.6,.45)):
        lp=linprog(pa*a+pb*b+c,A_ub=-M,b_ub=-np.ones(len(x)),bounds=(0,None),method='highs',options={'threads':1});assert lp.success
        v=lp.x;al,ar,bt=(k@v for k in (a,b,c));obj=(al*ar)**1.5*bt
        print(L,pa,pb,al,ar,bt,obj,flush=True)
        if obj<best-1e-8:
            best=obj;sel=np.flatnonzero(v>1e-10);scale=10**9;w=np.ceil(v[sel]*scale).astype('int64')+1;assert min(M[:,sel]@w)>=scale
            (HERE/f'asymmetric-{L}.json').write_text(json.dumps(dict(L=L,denominator=scale,rectangles=[[keys[j][0].hex(),keys[j][1].hex(),int(q)] for j,q in zip(sel,w)]),separators=(',',':'))+'\n')
        if quick:break

if __name__=='__main__':
    p=ArgumentParser();p.add_argument('L',type=int);p.add_argument('--quick',action='store_true');args=p.parse_args();solve(args.L,args.quick)
