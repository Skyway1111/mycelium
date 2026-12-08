"""Search literal cover LPs with restrictions of certified longer cuts and graph bisections."""
import sys,json
from functools import cache
from itertools import combinations
import numpy as np
from structural import HERE
sys.path.insert(0,str(HERE.parent/'xsetseed_astra_w22_periodic_scores'))
from literal_search import generate
from graph import relation

def fit(L):
    from scipy.sparse import hstack,csc_matrix
    from scipy.optimize import linprog
    n=1<<L;X,Y,base,masses,M=generate(L,'basic');keys=set(base)
    rects=json.loads((HERE.parent/'xsetseed_astra_w22_periodic_scores'/'literal-9.json').read_text())['rectangles']
    sets=np.unpackbits(np.array([np.frombuffer(bytes.fromhex(a),dtype=np.uint8) for a,b,w in rects]+[np.frombuffer(bytes.fromhex(b),dtype=np.uint8) for a,b,w in rects]),axis=1).astype(bool)
    x=np.arange(n)
    gray=x^(x>>1);rng=np.random.default_rng(2341);extra={}
    def put(a,b):
        u=np.packbits(a).tobytes();v=np.packbits(b).tobytes()
        key=tuple(sorted((u,v)))
        if key not in keys and key not in extra and a.any() and b.any():
            hits=(a[X]&b[Y]).astype(np.uint8)+(a[Y]&b[X])
            ind=np.flatnonzero(hits)
            if len(ind):extra[key]=(ind,hits[ind]*.5)
    for positions in combinations(range(9),L):
        bits=sum((gray>>i&1)<<j for i,j in enumerate(positions))
        missing=511^sum(1<<j for j in positions)
        pats={0,missing}
        while missing:
            low=missing&-missing;pats.add(low);missing-=low
        for fill in pats:
            for shift in [False,True]:
                g=(bits^fill) if not shift else (bits^(fill*(x>>L-1)))
                raw=g.copy()
                for delta in [1,2,4,8]:raw^=raw>>delta
                emb=sets[:,raw]
                for i in range(len(rects)):put(emb[i],emb[i+len(rects)])
    # Balanced/nonlinear bisections from geodesic distances on the actual graph.
    from scipy.sparse.csgraph import shortest_path
    dst=shortest_path(relation(L,0,0),directed=False,unweighted=True)
    for i in range(300):
        a,b=rng.integers(n,size=(2,3))
        v=dst[a].min(0)-dst[b].min(0)
        for level in sorted(set(v)):
            A=v<=level
            if .12*n<A.sum()<.88*n:
                put(A,A);put(~A,~A)
    more=list(extra);ind=[0];row=[];values=[];mass=[]
    for a,b in more:
        r,d=extra[a,b];row.append(r);values.append(d);ind.append(ind[-1]+len(r))
        nx=sum(x.bit_count() for x in a);ny=sum(x.bit_count() for x in b);mass.append((nx+ny,nx*ny))
    mat=csc_matrix((np.concatenate(values),np.concatenate(row),np.array(ind)),shape=(len(X),len(more)))
    M=hstack([M,mat],format='csc');mass=np.r_[masses,mass];names=list(base)+more
    a=mass[:,0]/(2*n);b=mass[:,1]/n**2
    typecost=(mass[:,1]/n**2)**.625
    typed=linprog(typecost,A_ub=-M,b_ub=-np.ones(len(X)),bounds=(0,None),method='highs',options={'threads':1})
    assert typed.success
    print('typed',L,typed.fun,flush=True)
    for price in [.35,.55,.8,1.,1.25,1.45,1.57,1.75,2.05]:
        sol=linprog(price*a+b,A_ub=-M,b_ub=-np.ones(len(X)),bounds=(0,None),method='highs',options={'threads':1})
        assert sol.success;v=sol.x;al=a@v;be=b@v;obj=al**3*be
        print(L,len(names),price,al,be,obj,flush=True)
        if obj<1-1e-7:
            take=np.flatnonzero(v>1e-10);w=np.ceil(v[take]*10**9).astype(np.int64)+1
            assert (M[:,take]@w).min()>=10**9
            (HERE/f'literal-{L}.json').write_text(json.dumps(dict(L=L,denominator=2*10**9,
               rectangles=[[names[j][0].hex(),names[j][1].hex(),int(q)] for j,q in zip(take,w)]))+'\n')
            break
if __name__=='__main__':fit(int(sys.argv[1]))
