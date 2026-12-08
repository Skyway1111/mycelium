"""Price every pair of ordered level sets from the joint-constant score dictionaries."""
import sys
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csc_matrix,hstack
from literal_search import generate,HERE

def fit(L):
    n=1<<L;x,y,base,_,initial=generate(L,'basic');source=[]
    for p in (HERE/'scores').glob(f'*-{L}-0-0.npz'):
        with np.load(p) as f:source.append((f['U'],f['V']))
    with np.load(HERE.parent/'xsetseed_astra_w21_highruns'/f'scores-{L}-0-0.npz') as f:source.append((f['left'],f['right']))
    order=[(np.argsort(-a[:,z],kind='stable'),np.argsort(-b[:,z],kind='stable')) for a,b in source for z in range(a.shape[1])]
    sizes=np.arange(1,n+1);length=lambda b:sum(int(x).bit_count() for x in b)
    row=lambda pair:tuple(map(length,pair))
    best=1
    for price in (.55,.8,1.35,.27):
        cols=list(base);M=initial;mass=np.array([row(k) for k in cols]);known=set(cols);pen=price*(sizes[:,None]+sizes)/(2*n)+sizes[:,None]*sizes/n**2
        for i in range(12):
            a=mass.sum(1)/(2*n);b=mass.prod(1)/n**2
            lp=linprog(price*a+b,A_ub=-M,b_ub=-np.ones(len(x)),bounds=(0,None),method='highs',options={'threads':1});assert lp.success
            v=lp.x;alpha=v@a;beta=v@b;obj=alpha**3*beta;print(L,price,i,obj,flush=True)
            if obj<best-1e-8:
                ix=np.flatnonzero(v>1e-9);den=10**8;w=np.ceil(v[ix]*den).astype('int64')+1
                assert min(M[:,ix]@w)>=den
                (HERE/f'literal-{L}.json').write_text(json.dumps(dict(L=L,denominator=2*den,rectangles=[[cols[k][0].hex(),cols[k][1].hex(),int(z)] for k,z in zip(ix,w)])))
                best=obj
            D=np.zeros((n,n));d=-lp.ineqlin.marginals;D[x,y]=D[y,x]=d/2;ii=x[x==y];D[ii,ii]*=2;new={}
            for u,t in order:
                V=D[np.ix_(u,t)].cumsum(0).cumsum(1)-pen;flat=V.ravel()
                for q in np.argpartition(flat,-4)[-4:]:
                    if flat[q]<1e-8:continue
                    s,r=divmod(int(q),n);A=np.zeros(n,bool);B=A.copy();A[u[:s+1]]=1;B[t[:r+1]]=1
                    k=tuple(sorted((np.packbits(A).tobytes(),np.packbits(B).tobytes())))
                    if k not in known:new[k]=float(flat[q])
            if not new:break
            good=np.flatnonzero((lp.lower.marginals<.0001)|(v>1e-9));M=M[:,good];mass=mass[good];cols=[cols[j] for j in good];entries=sorted(new,key=new.get,reverse=True)[:200]
            rr=[];vv=[];ind=[0]
            for a0,b0 in entries:
                A,B=[np.unpackbits(np.frombuffer(q,dtype='uint8')) for q in (a0,b0)];val=(A[x]*B[y]+A[y]*B[x])*.5;sel=np.flatnonzero(val);rr.extend(sel);vv.extend(val[sel]);ind.append(len(rr))
            M=hstack([M,csc_matrix((vv,rr,ind),shape=(len(x),len(entries)))],format='csc');cols.extend(entries);mass=np.r_[mass,[row(k) for k in entries]];known.update(entries)

if __name__=='__main__':fit(int(sys.argv[1]))
