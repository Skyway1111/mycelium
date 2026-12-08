"""Fractional literal covers from Gray subcubes, valuation classes, and local balls."""
from pathlib import Path
from argparse import ArgumentParser
from itertools import combinations
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csc_matrix
from graph import relation

HERE=Path(__file__).resolve().parent


def subsets(width):
    for k in range(width+1):
        for js in combinations(range(width),k):yield sum(1<<j for j in js)


def generate(L,mode):
    n=1<<L;x=np.arange(n);gray=x^(x>>1);val=np.array([((i&-i).bit_length()-1) if i else L-1 for i in range(n)])
    adj=relation(L,0,0);xi,yi=np.where(np.triu(adj)); edgeids=np.full_like(adj,-1,dtype=np.int32);edgeids[xi,yi]=np.arange(len(xi));edgeids[yi,xi]=np.arange(len(xi));cols=[];pieces=[];keys=set();mass=[];offsets=[0]
    def put(A,B=None):
        if B is None:B=A
        if not len(A) or not len(B):return
        a=np.zeros(n,dtype=bool);b=a.copy();a[A]=1;b[B]=1
        ka,kb=np.packbits(a).tobytes(),np.packbits(b).tobytes();key=(ka,kb) if ka<=kb else (kb,ka)
        if key in keys:return
        keys.add(key)
        if len(A)*len(B)<len(xi)//2:
            ids=edgeids[np.ix_(A,B)].ravel(); ids=ids[ids>=0];i,c=np.unique(ids,return_counts=True);c=c*(1+(xi[i]==yi[i]))
        else:
            hit=(a[xi]&b[yi]).astype(np.int8)+(a[yi]&b[xi]);i=np.flatnonzero(hit);c=hit[i]
        if not len(i):return
        # For a symmetric pair of ordered rectangles coefficients are in halves.
        cols.append(key);mass.append((len(A)+len(B),len(A)*len(B)));pieces.append((i.astype(np.int32),c.astype(np.uint8)));offsets.append(offsets[-1]+len(i))
    def cells(code):
        order=np.argsort(code); parts=np.split(order,np.flatnonzero(np.diff(code[order]))+1)
        return parts
    def add_partition(code,neighborhood=False):
        for A in cells(code):
            put(A)
            if neighborhood:put(A,np.flatnonzero(np.any(adj[A],axis=0)))
    for mask in subsets(L):
        k=mask.bit_count()
        if mode=='basic' and k>4:continue
        add_partition(gray&mask,k>=L-2)
        if k<=4:
            add_partition((gray&mask)+(val<<L))
            # A valuation singles out the unique second Gray change on double edges.
            for cut in (1,2,3):add_partition((gray&mask)+((val<cut).astype(int)<<L))
    for hi in range(1,L):
        low=(1<<hi)-1
        add_partition(x>>hi,True)
        # Two low reflections pair consecutive vertices on a bipartite cycle.
        for m in range(2,11):
            for start in range(2*(low+1)):
                group=np.arange(start,start+m+1)%(2*(low+1))
                A=np.flatnonzero(np.isin(x&low,(group[group%2==0]//2)&low));B=np.flatnonzero(np.isin(x&low,(-((group[group%2==1]+1)//2))&low));put(A,B)
    for center in x:
        d=np.array([int(i).bit_count() for i in (gray^center)])
        weakened=((gray^center)>>val)&1
        for dist in (d,2*d-weakened,3*d-2*weakened):
            for r in np.unique(dist):
                if r==dist.max():continue
                A=np.flatnonzero(dist<=r)
                if len(A)>n//2:continue
                put(A)
                if mode!='basic':
                    B=np.flatnonzero(dist<=r+1);put(A,B)
    for z in range(n):
        neigh=np.flatnonzero(adj[z]);put(np.array([z]),neigh);put(neigh)
    rows=np.concatenate([i for i,c in pieces]);data=np.concatenate([c for i,c in pieces]).astype(float)/2
    M=csc_matrix((data,rows,np.array(offsets)),shape=(len(xi),len(cols)))
    return xi,yi,cols,np.array(mass,dtype=float),M


def search(L,mode,output=None):
    x,y,cols,m,M=generate(L,mode);n=1<<L
    print('dictionary',L,len(cols),M.shape[0],M.nnz,flush=True)
    a=m[:,0]/(2*n);b=m[:,1]/n**2
    best=1; cert=None
    for price in (.08,.16,.32,.55,.85,1.2,1.6,2.2):
        lp=linprog(price*a+b,A_ub=-M,b_ub=-np.ones(len(x)),bounds=(0,None),method='highs',options={'threads':1})
        assert lp.success,lp.message
        p=lp.x;alpha=a@p;beta=b@p;obj=alpha**3*beta
        print(L,price,alpha,beta,obj,int((p>1e-8).sum()),flush=True)
        if obj<best-1e-9:
            best=obj;sel=np.flatnonzero(p>1e-10); scale=10**9
            weights=np.ceil(p[sel]*scale).astype(np.int64)+1
            assert (M[:,sel]@weights).min()>=scale
            cert=(weights,[(cols[j][0].hex(),cols[j][1].hex()) for j in sel],scale)
            import json
            denominator=2*scale
            compact=np.rint(15*p[sel]).astype(np.int64)
            if np.all(compact>0) and np.min(M[:,sel]@compact)>=15:
                weights=compact;denominator=30
            path=Path(output) if output else HERE/'tmp'/f'literal-{L}-fitted.json'
            path.write_text(json.dumps(dict(L=L,denominator=denominator,rectangles=[[u,v,int(w)] for (u,v),w in zip(cert[1],weights)]),separators=(',',':'))+'\n')
    return best

if __name__=='__main__':
    p=ArgumentParser();p.add_argument('L',type=int);p.add_argument('--mode',default='basic');p.add_argument('--output');args=p.parse_args();search(args.L,args.mode,args.output)
