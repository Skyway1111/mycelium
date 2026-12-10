"""Search balanced two-shore cut distributions whose maximum separation is below 1-2^-1/4."""
import argparse,csv
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csc_matrix
from structural import HERE
from bulk_price import W22
from graph import relation
from price_literals import orbits


def scan(L,steps,pop):
    n=1<<L
    G=relation(L,0,0);x,y=np.where(np.triu(G));group,orbit,mass,m=orbits(L,G,x,y)
    rng=np.random.default_rng(230491+L);cuts={};A=np.arange(n);sign=np.array([1.,-1.])
    def encode(a,b,add=True):
        v=(a[x]!=b[y]).astype(float)+(a[y]!=b[x])
        counts=np.bincount(orbit,weights=v,minlength=m).astype('int16')
        key=counts.tobytes()
        if add and key not in cuts:cuts[key]=(a.copy(),b.copy(),counts/(2*mass))
        return key
    def split(scores):
        ix=np.argpartition(scores,n//2,axis=1)[:,n//2:]
        s=np.full(scores.shape,-1.);np.put_along_axis(s,ix,1.,axis=1);return s
    for z in range(1,n):
        a=sign[np.array([(int(v)&z).bit_count()%2 for v in A])];encode(a,a)
    for it in range(steps):
        vals=list(cuts.values());mat=np.stack([c[2] for c in vals],axis=1)
        cols=len(vals);c=np.r_[np.zeros(cols),1.];M=np.c_[mat,-np.ones(m)]
        sol=linprog(c,A_ub=csc_matrix(M),b_ub=np.zeros(m),A_eq=np.c_[np.ones((1,cols)),0.],
                    b_eq=[1.],bounds=(0,None),method='highs',options={'threads':1})
        assert sol.success
        if it%5==0:print(L,it,cols,sol.fun,flush=True)
        if (1-sol.fun)**4>.5+1e-8:
            den=10**6;w=np.ceil(sol.x[:-1]*den).astype('int64');active=np.flatnonzero(w)
            # Transposes, both sign choices and every automorphic image give literal rectangles.
            import json
            cert={}
            for j in active:
                a,b,_=vals[j]
                for perm in group:
                    for s in (-1,1):
                        ka,kb=(np.packbits(v[perm]==s).tobytes().hex() for v in (a,b))
                        pair=tuple(sorted((ka,kb)));cert[pair]=cert.get(pair,0)+int(w[j])
            out=[]
            for (a,b),z in cert.items():
                u,v=(np.unpackbits(np.frombuffer(bytes.fromhex(t),np.uint8)).astype('int64') for t in (a,b))
                out.append(z*(u[x]*v[y]+u[y]*v[x]))
            denominator=int(np.sum(out,axis=0).min())
            total=sum(cert.values())*2
            # Each rectangle has side density 1/2 on both shores and area 1/4.
            assert total**4<32*denominator**4
            (HERE/f'literal-{L}.json').write_text(json.dumps(dict(L=L,denominator=denominator,
               rectangles=[[a,b,w] for (a,b),w in cert.items()]))+'\n')
            return
        dual=-sol.ineqlin.marginals
        p=dual[orbit]/(2*mass[orbit]);W=np.zeros((n,n));W[x,y]+=p;W[y,x]+=p
        active=np.flatnonzero(sol.x[:-1]>1e-8)
        seeds=rng.normal(size=(pop,n))
        for i in range(pop//2):
            a,b,_=vals[rng.choice(active)]
            seeds[i]=a*np.where(rng.random(n)<rng.uniform(.01,.28),-1,1)+rng.normal(0,.01,n)
        eig,V=np.linalg.eigh(W);V=V[:,np.argsort(-abs(eig))[:10]]
        seeds[-pop//4:]=rng.normal(size=(pop//4,10))@V.T
        aa=split(seeds);bb=aa
        for j in range(15):
            v=aa@W
            noise=0.0002 if j<6 else 1e-11
            bb=split(v+rng.normal(0,noise,v.shape));aa=split(bb@W.T+rng.normal(0,noise,v.shape))
        scores=(1-(aa*(bb@W.T)).sum(1))/2
        old=len(cuts)
        for j in np.argsort(scores):
            if scores[j]>=sol.fun-1e-8:break
            encode(aa[j],bb[j])
            if len(cuts)>=old+36:break
        if old==len(cuts):break
    print('last',L,it,sol.fun,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('L',type=int);p.add_argument('--steps',type=int,default=80)
    p.add_argument('--pop',type=int,default=192);a=p.parse_args();scan(a.L,a.steps,a.pop)
