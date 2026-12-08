"""Price unrestricted literal rectangles against the current LP dual by coordinate ascent."""
from itertools import permutations
import argparse,json,sys
import numpy as np
from structural import HERE
sys.path.insert(0,str(HERE.parent/'xsetseed_astra_w22_periodic_scores'))
from graph import relation
from literal_search import generate
from scipy.optimize import linprog
from scipy.sparse import csc_matrix

def orbits(L,graph,x,y):
    from scipy.sparse.csgraph import connected_components
    n=1<<L;v=np.arange(n);g=v^(v>>1);back=np.argsort(g);deg=graph.sum(1);reps=[]
    # Degree layers are a cheap necessary invariant before checking adjacency.
    group=[];ids=np.full((n,n),-1,int);ids[x,y]=ids[y,x]=np.arange(len(x))
    changes=np.flatnonzero(deg==deg[0]);E=len(x)
    for perm in permutations(range(L)):
        z=sum(((g>>i)&1)<<j for i,j in enumerate(perm))
        for shift in changes:
            h=back[z^g[shift]]
            if not np.array_equal(deg,deg[h]):continue
            perm_edges=ids[h[x],h[y]]
            if min(perm_edges)>=0:group.append(h);reps.append(perm_edges)
    node=np.tile(np.arange(E),len(reps));adj=csc_matrix((np.ones(len(node)),(node,np.reshape(reps,-1))),shape=(E,E));count,idx=connected_components(adj,directed=False)
    return group,idx,np.bincount(idx),count

def work(L,prices,steps):
    N=1<<L;G=relation(L,0,0);x,y,base,masses,_=generate(L,'basic');group,orbit,size,m=orbits(L,G,x,y);rng=np.random.default_rng(23711+L)
    print('group',len(group),'orbits',m,flush=True)
    startA=np.unpackbits(np.array([np.frombuffer(a,'uint8') for a,b in base]),axis=1);startB=np.unpackbits(np.array([np.frombuffer(b,'uint8') for a,b in base]),axis=1)
    def column(a,b):
        v=a[x]*b[y]+a[y]*b[x];return np.bincount(orbit,weights=v,minlength=m)/(2*size)
    def key(v):return tuple(map(int,np.rint(2*v*size)))
    def packed(a):return np.packbits(a).tobytes()
    def u8(a):return np.unpackbits(np.frombuffer(a,'uint8'))
    initial={}
    for a,b in zip(startA,startB):
        z=column(a,b);ab=int(a.sum()+b.sum()),int(a.sum()*b.sum());initial.setdefault((ab,key(z)),(packed(a),packed(b),z))
    population=768
    for price in prices:
        cols=initial.copy();U=np.arange(N);row=np.empty((N,N));best=np.inf
        for it in range(steps):
            keys=list(cols);area=np.array([i[0] for i in keys],float);aa=area[:,0]/(2*N);bb=area[:,1]/N**2
            M=np.array([v[2] for v in cols.values()]).T
            lp=linprog(price*aa+bb,A_ub=-csc_matrix(M),b_ub=-np.ones(m),bounds=(0,None),method='highs',options={'threads':1});assert lp.success
            weights=lp.x;al=weights@aa;beta=weights@bb;value=al**3*beta
            if it%4==0 or value<best-1e-6:print(L,price,it,len(cols),al,beta,value,flush=True)
            best=min(best,value)
            if value<1-1e-7:
                den=10**8;cert={}
                for j in np.flatnonzero(weights>1e-10):
                    A,B=[u8(q) for q in cols[keys[j]][:2]];wt=int(np.ceil(den*weights[j]))+1
                    for h in group:
                        a,b=packed(A[h]).hex(),packed(B[h]).hex();k=tuple(sorted((a,b)));cert[k]=cert.get(k,0)+wt
                data={'L':L,'denominator':2*len(group)*den,'rectangles':[[a,b,z] for (a,b),z in cert.items()]};path=HERE/f'literal-{L}.json';path.write_text(json.dumps(data)+'\n');return
            # Signed interaction after subtracting product-area cost. Each shore best
            # response selects every positive column, including non-equal size pairs.
            dual=-lp.ineqlin.marginals;row.fill(0);d=dual[orbit]/(2*size[orbit]);row[x,y]=row[y,x]=d;diag=x==y;row[x[diag],y[diag]]*=2
            row-=1/N**2;t=price/(2*N)
            live=np.flatnonzero(weights>1e-10)
            selected=[cols[keys[j]] for j in live]
            A=(rng.random((population,N))<rng.uniform(.07,.9,(population,1))).astype(float)
            for j in range(population//2):
                v=selected[rng.integers(len(selected))];A[j]=np.logical_xor(u8(v[rng.integers(2)]), rng.random(N)<rng.uniform(.005,.25))
            ev,V=np.linalg.eigh(row);V=V[:,np.argsort(-abs(ev))[:12]]
            proj=rng.normal(size=(population//4,12))@V.T
            A[-len(proj):]=proj>np.quantile(proj,.5,axis=1)[:,None]
            penalty=t;B=A.copy()
            for j in range(21):
                score=A@row;B=score>penalty;A=(B@row.T>penalty).astype(float)
                if j==4:penalty=t*.92
                if j==8:penalty=t
            gain=(A*(B@row.T)).sum(1)-t*(A.sum(1)+B.sum(1));added=0
            for j in np.argsort(-gain):
                if gain[j]<1e-8:break
                a=A[j].astype(np.uint8);b=B[j].astype(np.uint8);z=column(a,b);ab=int(a.sum()+b.sum()),int(a.sum()*b.sum());k=ab,key(z)
                if k not in cols:cols[k]=(packed(a),packed(b),z);added+=1
                if added==95:break
            if not added:break
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('L',type=int);ap.add_argument('--prices',default='1.45,1.1,.8,.55,.35,1.7');ap.add_argument('--steps',type=int,default=32);a=ap.parse_args();work(a.L,list(map(float,a.prices.split(','))),a.steps)
