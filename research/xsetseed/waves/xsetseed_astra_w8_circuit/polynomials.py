"""Finite root-set sweep for one-sided exact cardinality filters, including squares."""
from collections import Counter
from math import comb, prod

def frontier(m,counts):
    best=None
    for z in range(1<<m):
        roots=[i+1 for i in range(m) if z>>i&1]
        values=[prod(j-v for v in roots) for j in range(m+1)]
        lo=values[0]
        choices=[('sq',[v*v for v in values])]
        if all(v*lo>=0 for v in values):
            choices.append(('raw',[v if lo>0 else -v for v in values]))
        for kind,vals in choices:
            size=0
            for i in range(m+1):
                if vals[0]:size+=comb(m,i)
                vals=[b-a for a,b in zip(vals,vals[1:])]
            kept=sum(v for k,v in counts.items() if k not in roots)
            if roots and (best is None or size**3*kept < best[0]):
                best=(size**3*kept,size,kept,roots,kind)
    return best

if __name__=='__main__':
    for r in range(3,13):
        # Parity is enforced exactly by splitting feature identifiers by endpoint parity.
        # Only the r-2 adjacent suffix windows can violate the predicate.
        counts=Counter()
        for diff in range(1,1<<r,2):
            z=((1<<r)-1)^diff
            counts[(z&(z>>1)).bit_count()]+=1
        print('carry',r,frontier(r-2,counts))
    for m in range(1,5):
        counts={k:comb(m,k)*3**(m-k) for k in range(m+1)}
        print('crown',m,frontier(m,counts))
