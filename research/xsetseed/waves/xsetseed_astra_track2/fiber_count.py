"""Exact census of dimension for the affine carry-and-fixed-signed-difference partition."""
from collections import Counter
import itertools,json
from model import G,parameters,pivots
from fiber import fiber

def count(n):
    mask,a,b=parameters(n); r=n-2*a; total=Counter()
    for start_mid in (0,1):
        for start_top in ((0,1) if r else (0,)):
            initial=(0,start_mid,start_top,0)
            states=Counter({initial:1})
            for j in range(a):
                indices=[j,j+a]+([j+2*a] if j<r else [])
                m=len(indices)
                new=Counter()
                for (*carry,d),ways in states.items():
                    g=[G>>i&1 for i in indices]
                    diff=[x^c for x,c in zip(g,carry)]
                    free=sum(1<<i for i,v in enumerate(diff) if not v or indices[i]==n-1)
                    equations=[]
                    for i,k in enumerate(indices):
                        if k<n-1 and (diff[i]^(diff[i+1] if i+1<m else 0)):
                            equations.append(((1<<i)|(1<<(i+1)))&free)
                    dim=free.bit_count()-len(pivots(equations))
                    for raw in itertools.product(range(2),repeat=m):
                        dest=[(g[i]+carry[i]+raw[i])>>1 for i in range(m)]
                        # The outgoing top carry is discarded when its limb ends.
                        if m==2:dest.append(0)
                        elif j+1==r:dest[2]=0
                        new[tuple(dest)+(d+dim,)]+=ways
                states=new
            for (last_low,last_mid,_,d),ways in states.items():
                if last_low==start_mid and (not r or last_mid==start_top): total[d]+=ways
    assert sum(total.values())==1<<n
    if n<=16:assert total==Counter(len(fiber(u,n)) for u in range(1<<n))
    assert all(c%(1<<d)==0 for d,c in total.items())
    return dict(n=n,seeds=dict(sorted(total.items())),fibers={d:c>>d for d,c in sorted(total.items())},count=sum(c>>d for d,c in total.items()))
if __name__=='__main__':print(json.dumps([count(n) for n in (12,16,20,24,64)],indent=1))
