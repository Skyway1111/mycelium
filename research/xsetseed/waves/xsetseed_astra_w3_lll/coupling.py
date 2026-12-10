"""Mean number of distinct signed window-difference tuples, with all carries."""
from collections import Counter
from itertools import product
import json
from fractions import Fraction
from functools import lru_cache
from pathlib import Path


def transfer(d):
    # Window zero defines x and y; higher windows XOR anchor-specific masks.
    @lru_cache(None)
    def row(state):
        counts=Counter()
        for a,b in product(range(1<<(d-1)),repeat=2):
            dest=[0]*(1<<d)
            for c in range(1<<d):
                if not (state>>c&1):continue
                for x,y in product(range(2),repeat=2):
                    bits=borrows=0
                    for j in range(d):
                        xx=x^((a<<(1))>>j&1);yy=y^((b<<1)>>j&1)
                        v=xx-yy-(c>>j&1)
                        borrows|=int(v<0)<<j;bits|=(v&1)<<j
                    dest[bits]|=1<<borrows
            counts.update(t for t in dest if t)
        return counts
    return row


def mean(d,kmax):
    transition=transfer(d);dp={1:1}
    for k in range(1,kmax+1):
        nxt=Counter()
        for st,count in dp.items():
            for t,mult in transition(st).items():nxt[t]+=count*mult
        dp=nxt
        yield Fraction(sum(st.bit_count()*v for st,v in dp.items()),1<<(2*(d-1)*k))


def brute(d,k):
    m=1<<k
    total=0
    for labels in product(range(m),repeat=2*(d-1)):
        a=(0,*labels[:d-1]);b=(0,*labels[d-1:])
        total+=len({tuple((x^aa)-(y^bb) for aa,bb in zip(a,b)) for x,y in product(range(m),repeat=2)})
    return Fraction(total,m**(2*(d-1)))


if __name__=='__main__':
    out={}
    for d in (2,3):
        seq=list(mean(d,64))
        assert seq[:2]==[brute(d,k) for k in (1,2)]
        out[d]=[str(x) for x in seq]
    Path(__file__).with_name('coupling.json').write_text(json.dumps(out,indent=1)+'\n')

