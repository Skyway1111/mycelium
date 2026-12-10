"""Exact block nuclear-norm and positive-on-edges dual certificates."""
from carry import masks

def transform(a):
    for i in range(len(a).bit_length()-1):
        h=1<<i
        for j in range(0,len(a),2*h):
            for k in range(j,j+h):
                a[k],a[k+h]=a[k]+a[k+h],a[k]-a[k+h]

def certificate(r):
    # A single opposite-parity component, indexed only by suffix bits.
    good=[d>>1 for d in masks(r)]
    n=1<<(r-1)
    vals=[0]*n
    for d in good:vals[d]=1
    transform(vals)
    dual=[(x>0)-(x<0) for x in vals]
    transform(dual)
    assert sum(dual[d] for d in good)==sum(map(abs,vals))
    return n,sum(map(abs,vals)),min(dual[d] for d in good)

if __name__=='__main__':
    for r in (3,6,9,11,12,16):
        print(r,*certificate(r))
