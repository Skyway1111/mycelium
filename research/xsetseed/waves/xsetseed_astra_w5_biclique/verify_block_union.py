"""Exact deduplicated-union certificates for free-boundary carry blocks 1..8."""
import json
from fractions import Fraction as F
from pathlib import Path

def check(B):
    N=1<<B;mask=N-1;h=sum(1<<i for i in range(0,B,2))
    weights=[F(0)]*N
    Z=[z for z in range(N) if not z & (z>>1)]
    if B==8:
        c=json.loads(Path('block8_witness.json').read_text())
        assert len(c['nums'])==len(Z)
        for z,v in zip(Z,c['nums']):weights[z]=F(v,c['den'])
    else:
        for z in Z:
            weights[z]=F(1 if z&1 else 2,3*2**(B-1-(z&(mask>>1)).bit_count()))
    assert min(weights)>=0 and sum(weights)==1
    eta=1/(N*max(weights))
    # With zero lower incoming carry and free upper carry, every support mask is physical.
    diffs={v^((v+h+e)&mask) for v in range(N) for e in (0,1)}
    assert all((mask^z) in diffs for z in Z)
    for j in range(B):
        for i in range(N):
            if i&(1<<j):continue
            k=i|(1<<j); weights[i],weights[k]=weights[i]+weights[k],weights[i]-weights[k]
    rho=max(abs(x) for x in weights[1:])
    assert rho<1
    edges=0
    for x in range(N):
        row={((u+c)^(v+h+e))&mask for v in range(N) for u in [v^x]
             for c in (0,1) for e in (0,1)}
        edges+=len(row)
    density=F(edges,N*N)
    upper=next(F(i,1000) for i in range(1000,3001) if F(i,1000)**3*density>=1)
    budget=(upper**2+upper+1)*(2*upper-1)/(2*upper**3)
    cost=1/(1-rho)-eta
    assert cost<=budget
    return dict(B=B,edges=edges,rho=str(rho),minorization=str(eta),cost=str(cost),
                upper_load=str(upper),certified_union_optimum=1)
if __name__=='__main__':
    for b in range(1,9): print(json.dumps(check(b)))
