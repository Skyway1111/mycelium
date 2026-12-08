"""Exact two-limb incidence counts, modulo the common free top orbit."""
import argparse
from random import Random

import numpy as np


def count(n):
    a,b=(30*n+32)//64,(27*n+32)//64
    delta=max(1,a//4)
    s=n-delta-2*b
    k=max(delta,round(9*n/64))
    assert s>=0 and s+k<=b
    D=n-delta
    N=1 << n
    mask=(1 << D)-1
    bands=((1 << k)-1)*((1 << s)+(1 << (s+b)))
    out=mask ^ bands
    rnd=Random(15201+n)
    B=1 << b
    choices={'unit':1, 'short':(1 << (max(2,round(15*n/64))-1))|rnd.getrandbits(max(2,round(15*n/64))-1)|1,
             'half':(1 << (n//2-1))|rnd.getrandbits(n//2-1)|1}
    choices['high']=choices['half'] | (rnd.getrandbits(n-n//2)<<(n//2))
    for kind,q in choices.items():
        dist=min(min(q*u%B,(-q*u)%B) for u in range(1,1<<k))
        short=dist>=(1 << k)
        if n<64:
            # Group right-shift preimages by their actual cleared middle bits,
            # not just their pre-shift labels.
            x=np.arange(1 << D,dtype=np.uint64)
            w=q*x & mask
            y=x.copy()
            for j in range(b,n,b):
                y^=x>>j
            pair=((y & out)<<D) | (w & out)
            links=len(np.unique(pair))
            if short:
                assert links==1 << D
            if kind=='unit':
                assert links==1 << (D-2*k)
            yield [n,kind,q,k,delta,dist,int(short),len(x),links,0,0]
        else:
            # Three complete input cosets below the top orbit. At each start
            # verify the entire top orbit on the two extreme digit pairs.
            t=np.arange(1 << (2*k),dtype=np.uint64)
            for sample in range(3):
                fixed=rnd.getrandbits(D)&out
                x=np.uint64(fixed)| ((t% (1 << k))<<s) | ((t>>k)<<(s+b))
                y=x^(x>>b)^(x>>(2*b))
                assert np.all((y&out)==(y[0]&np.uint64(out)))
                links=len(np.unique((q*x)&out))
                if short: assert links==1 << (2*k)
                if kind=='unit': assert links==1
                tops=0
                for val in (int(x[0]),int(x[-1])):
                    ws=[(q*(val+(hi<<D)))%(1<<n) for hi in range(1 << delta)]
                    ys=[(z^(z>>b)^(z>>(2*b))) & out
                        for z in (val+(hi<<D) for hi in range(1 << delta))]
                    assert len({w>>D for w in ws})==len(ws) and len(set(ys))==1
                    tops+=len(ws)
                yield [n,kind,q,k,delta,dist,int(short),len(x),links,tops,fixed]


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('n',nargs='*',type=int)
    args=ap.parse_args()
    print('n,family,K2,limb_width,top,shortest_vertical,certificate,base_points,distinct_links,top_checks,fixed_exterior',flush=True)
    for n in args.n or [*range(12,25),64]:
        for row in count(n): print(*row,sep=',',flush=True)
