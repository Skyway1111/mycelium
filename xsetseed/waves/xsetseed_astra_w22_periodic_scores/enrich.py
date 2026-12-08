"""Price arbitrary additional rectangles against the LP's actual edge dual."""
from argparse import ArgumentParser
import json
import numpy as np
from scipy.sparse import hstack,csc_matrix
from scipy.optimize import linprog
from threadpoolctl import threadpool_limits
from literal_search import generate,HERE


def improve(L,prices,rounds,trials,seed):
    x,y,base,_,initial=generate(L,'basic');n=1<<L;rng=np.random.default_rng(seed);best=1
    path=HERE/f'literal-{L}.json'
    if path.exists():
        from proofs import literal
        best=float(literal(L)[1]);print('previous',best,flush=True)
    for price in prices:
        cols=list(base);M=initial;sets=set(cols);masses=lambda z:np.array([[sum(int(i).bit_count() for i in k) for k in pair] for pair in z])
        size=masses(cols)
        for rep in range(rounds):
            a=size.sum(1)/(2*n);b=size.prod(1)/n**2;cost=price*a+b
            lp=linprog(cost,A_ub=-M,b_ub=-np.ones(len(x)),bounds=(0,None),method='highs',options={'threads':1})
            assert lp.success
            p=lp.x;sel=np.flatnonzero(p>1e-9);alpha=a@p;beta=b@p;obj=alpha**3*beta
            print(L,price,rep,f'{alpha:.8f}',f'{beta:.8f}',f'{obj:.9f}',len(sel),flush=True)
            if obj<best-1e-8:
                best=obj;scale=10**9;ww=np.ceil(p[sel]*scale).astype(np.int64)+1;assert min(M[:,sel]@ww)>=scale
                path.write_text(json.dumps(dict(L=L,denominator=2*scale,rectangles=[[cols[j][0].hex(),cols[j][1].hex(),int(w)] for j,w in zip(sel,ww)]),separators=(',',':'))+'\n')
            d=-lp.ineqlin.marginals;D=np.zeros((n,n));D[x,y]=D[y,x]=d/2;D[x[x==y],x[x==y]]*=2
            # Separately explore many local basins of the nonconvex rectangle pricing problem.
            seeds=[cols[j][rng.integers(2)] for j in sel for _ in range(3)]
            seeds += [cols[j][rng.integers(2)] for j in rng.integers(len(cols),size=trials//2)]
            words=np.unpackbits(np.array([np.frombuffer(k,dtype=np.uint8) for k in seeds]),axis=1).astype(float)
            flips=rng.random((len(words),1))**3*.4;words=np.abs(words-(rng.random(words.shape)<flips))
            extra=(rng.random((trials//2,n))<2**rng.uniform(-np.log2(n),-.12,(trials//2,1))).astype(float)
            B=np.concatenate([words,extra]);cand={};pen=price/(2*n)
            for sweep in range(7):
                mass=B@D;sz=B.sum(1,keepdims=True);A=(mass>pen+sz/n**2).astype(float)
                gain=(mass*A).sum(1)-pen*(sz[:,0]+A.sum(1))-sz[:,0]*A.sum(1)/n**2
                keep=np.flatnonzero(gain>1e-7)
                for i in keep:
                    ka,kb=np.packbits(A[i]>0).tobytes(),np.packbits(B[i]>0).tobytes();key=(ka,kb) if ka<=kb else (kb,ka)
                    if key not in sets:cand[key]=max(cand.get(key,0),gain[i])
                B=A
            if not cand:break
            chosen=sorted(cand,key=cand.get,reverse=True)[:350];rows=[];values=[];ind=[0]
            for pair in chosen:
                A,B=[np.unpackbits(np.frombuffer(k,dtype=np.uint8)).astype(bool) for k in pair];s=(A[x]&B[y]).astype(np.int8)+(A[y]&B[x]);i=np.flatnonzero(s);rows.append(i);values.append(s[i]*.5);ind.append(ind[-1]+len(i))
            # Purge high-reduced-cost columns while retaining the original working basis.
            if rep==0 or M.shape[1]>6000:
                live=np.flatnonzero((lp.lower.marginals<=.0005)|(p>0));M=M[:,live];cols=[cols[j] for j in live];size=size[live];sets=set(cols)
            W=csc_matrix((np.concatenate(values),np.concatenate(rows),np.array(ind)),shape=(len(x),len(chosen)))
            M=hstack([M,W],format='csc');size=np.r_[size,masses(chosen)];cols.extend(chosen);sets.update(chosen)
    return best

if __name__=='__main__':
    cli=ArgumentParser();cli.add_argument('L',type=int);cli.add_argument('--prices',default='.68,1.25,.4,.18');cli.add_argument('--rounds',type=int,default=18);cli.add_argument('--trials',type=int,default=1750);cli.add_argument('--seed',type=int,default=22);args=cli.parse_args()
    with threadpool_limits(limits=2):improve(args.L,[float(v) for v in args.prices.split(',')],args.rounds,args.trials,args.seed)
