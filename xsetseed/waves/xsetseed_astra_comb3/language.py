"""Physical low-half language of a fixed second-round offset, retaining union semantics."""
from functools import cache
from collections import Counter
import random
from widths import K1, K2, G


def basis(rows):
    pivots={}
    for row in rows:
        while row:
            i=row.bit_length()-1
            if i not in pivots:
                pivots[i]=row
                break
            row ^= pivots[i]
    return pivots


def independent(rng,n,count):
    rows=[]
    while len(rows)<count:
        v=rng.getrandbits(n)
        if len(basis(rows+[v]))>len(rows):rows.append(v)
    return rows


def inputs(n):
    # Match Way 1 trial zero exactly.
    rng=random.Random(0xaced70+n*1237)
    while True:
        B=[rng.getrandbits(n) for i in range(n)]
        if len(basis(B))==n:break
    seed, raw =rng.getrandbits(n), rng.getrandbits(n)
    mask=(1<<n)-1
    a=(30*n+32)//64
    def first(u):
        u &= mask
        return K1*(u^(u>>a))&mask
    return B,(first(raw+G)-first(raw))&mask,seed


@cache
def single_next(dl,dh,fix_a,fix_b,end,state):
    to=[0]*4
    for c in range(4):
        if (state>>c)&1:
            for a in (0,1):
                if fix_a!=-1 and a!=fix_a:continue
                for b in (0,1):
                    if fix_b!=-1 and b!=fix_b:continue
                    l=a+dl+(c&1)
                    h=b+dh+(c>>1)
                    if end!=-1 and (l>>1)!=end:continue
                    to[(a^b)|(((l^h)&1)<<1)] |= 1<<((l>>1)+2*(h>>1))
    return tuple(to)


def witness(n):
    B,d,y=inputs(n)
    s=(27*n+32)//64
    m=n//2
    carry=((y% (1<<s))+(d% (1<<s)))>>s
    fix=(y>>s)% (1<<(m-s))
    yh=(y+d)% (1<<n)
    return fix,carry,y^(y>>s),yh^(yh>>s)


def automaton(n,union=False,cap=50000,case=None):
    B,d,_=inputs(n)
    s=(27*n+32)//64
    m=n//2
    cases=[(f,c) for f in range(1<<(m-s)) for c in range(2)] if union else [witness(n)[:2] if case is None else case]
    current=[tuple(1<<(2*c) for f,c in cases)]
    layers=[]
    for i in range(m):
        pars=[(d>>i&1,d>>(i+s)&1, f>>(i-s)&1 if i>=s else -1,
               f>>i&1 if i<m-s else -1, c if i==s-1 else -1) for f,c in cases]
        nxt={}
        layer=[]
        for st in current:
            children=zip(*(single_next(*p,t) for p,t in zip(pars,st)))
            layer.append(tuple(nxt.setdefault(q,len(nxt)) if any(q) else -1 for q in children))
        if len(nxt)>cap:raise ValueError((i+1,len(nxt)))
        layers.append(layer)
        current=list(nxt)
    return layers


def count(layers,initial=0):
    counts={initial:1}
    for layer in layers:
        new=Counter()
        for s,v in counts.items():
            for t in layer[s]:
                if t>=0:new[t]+=v
        counts=new
    return sum(counts.values())


def start(n,layers,fixed):
    _,_,l,h=witness(n)
    s=0
    for i in range(fixed):
        s=layers[i][s][(l>>i&1)+2*(h>>i&1)]
        assert s>=0
    return s,l% (1<<fixed),h% (1<<fixed)


def minimize(L):
    ids=[0]*(1+max(max(row) for row in L[-1]))
    layers=[]
    for layer in reversed(L):
        index={}
        last=ids
        ids=[]
        for row in layer:
            sig=tuple(last[v] if v>=0 else -1 for v in row)
            if max(sig)<0:
                ids.append(-1)
            else:
                ids.append(index.setdefault(sig,len(index)))
        layers.append(list(index))
    assert ids==[0]
    return layers[::-1]
