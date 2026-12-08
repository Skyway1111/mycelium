"""Exhaust arbitrary per-vertex one-digit pullbacks of the nine-bit literal certificate."""
from fractions import Fraction as Q
from itertools import product
import csv,json
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from bulk_price import HERE,W22
from graph import relation


def main():
    source=json.loads((W22/'literal-9.json').read_text());d=source['denominator']
    masks=[];C=np.zeros((512,512),np.int16)
    for u,v,w in source['rectangles']:
        a,b=[np.unpackbits(np.frombuffer(bytes.fromhex(z),np.uint8)).astype(np.int16) for z in (u,v)]
        for A,B in ((a,b),(b,a)):masks.append((A,B,w));C+=w*(A[:,None]*B)
    n=256;vertex=np.arange(n);x,y=np.where(relation(8,0,0))
    with (HERE/'literal-lifts.csv').open('w') as f:
        out=csv.writer(f,lineterminator='\n')
        out.writerow('coordinates position strongly_connected_components covering_maps best_squared_objective'.split())
        for kind,j in product(('binary','Gray'),range(9)):
            z=vertex if kind=='binary' else vertex^(vertex>>1)
            h=(z&((1<<j)-1))|((z>>j)<<(j+1))
            if kind=='Gray':
                for delta in (1,2,4,8):h^=h>>delta
            options=[h,h^(1<<j if kind=='binary' else (2<<j)-1)]
            left=[];right=[]
            for a,b in product(range(2),repeat=2):
                forbidden=C[options[a][x],options[b][y]]<d
                p=2*x[forbidden]+a;q=2*(n+y[forbidden])+b
                left.extend((p,q));right.extend((q^1,p^1))
            left=np.concatenate(left);right=np.concatenate(right)
            graph=coo_matrix((np.ones(len(left),np.uint8),(left,right)),shape=(4*n,4*n))
            size,scc=connected_components(graph,directed=True,connection='strong')
            num=0;best=None
            if all(scc[::2]!=scc[1::2]):
                opposite={int(scc[g]):int(scc[g^1]) for g in range(4*n)}
                reps=[g for g,opp in opposite.items() if g<opp]
                assert len(reps)<=10
                for choices in product((0,1),repeat=len(reps)):
                    selected={g if b else opposite[g] for g,b in zip(reps,choices)}
                    bits=np.isin(scc,list(selected))
                    if np.any(bits[left]&~bits[right]):continue
                    num+=1
                    a,b=(np.where(bit,options[1],options[0]) for bit in np.split(bits[1::2],2))
                    assert min(C[a[x],b[y]])>=d
                    l=r=vol=0
                    for A,B,w in masks:
                        la=int(A[a].sum());rb=int(B[b].sum())
                        l+=w*la;r+=w*rb;vol+=w*la*rb
                    sq=Q(l*r,(n*d)**2)**3*Q(vol,n*n*d)**2
                    best=sq if best is None else min(best,sq)
            out.writerow((kind,j,size,num,'' if best is None else str(best)))
if __name__=='__main__':main()
