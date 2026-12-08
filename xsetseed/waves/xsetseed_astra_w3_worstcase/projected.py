"""Native lower certificate for the actual Wave 2D sorted single-projection join."""
from fractions import Fraction
from itertools import product
import json
import numpy as np
G=0x9e3779b97f4a7c15;K=0xbf58476d1ce4e5b9;J=0x94d049bb133111eb
def search(k,d,qs=(15289,)):
    m=1<<(64-k); inv=pow(K,-1,m); p=64-k-d
    if p<54:return []
    radii=[q*((1<<35)-2)+((1<<k)-1)*sum(abs(((q*inv*(1<<i)+m//2)%m)-m//2) for i in [64-k-27,64-k-54]) for q in qs]
    H=1<<d
    wt=np.arange(H,dtype=np.int64)[None,:];carry=np.arange(H,dtype=np.int64)[:,None]
    xt=((J%H)*wt+carry)%H
    slopes=[[q*inv*(1<<i)%m for i in (p,p-27,p-54)] for q in qs]
    results=[]
    for tau in range(1,H):
        wr=((xt^tau)-carry)*pow(J,-1,H)%H
        tops=[(wr-wt)*t[0] for t in slopes]
        count=0;upper=0
        for mid,low in product(range(H),repeat=2):
            ok=np.ones(wr.shape,dtype=bool)
            for top,ss,q,rad in zip(tops,slopes,qs,radii):
                val=top+((wr^mid)-(wt^mid))*ss[1]+((wr^mid^low)-(wt^mid^low))*ss[2]-(q*G%m)
                norms=np.abs(((val+m//2)&(m-1))-m//2)
                ok&=norms<=rad
            hits=ok.sum(axis=1)
            count+=int(hits.min());upper+=int(hits.max())
        results.append((count/H**3,upper/H**3,k,d,hex(tau<<p),count,H**3,radii))
    return results
if __name__=='__main__':
    import sys
    qs=(15289,289426,12738) if len(sys.argv)>1 else (15289,)
    data=[r for d in range(1,6) for r in search(5,d,qs)]
    print(json.dumps(sorted(data,reverse=True)[:10],indent=2))
