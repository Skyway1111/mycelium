from collections import Counter, defaultdict
from itertools import product
import json


def mask(n):
    return (1 << n)-1


def undo(x,b,n):
    jump=b
    while jump<n:
        x ^= x>>jump
        jump *= 2
    return x


def prove_case(n,k,q):
    a,b = (30*n+32)//64,(27*n+32)//64
    s=n-2*a
    t=n-k-2*b
    p=a+q
    assert 0 < t <= s <= q <= a-2 and q >= t+k
    # Choose the strongest enumerated t-bit limb relation with an odd low stride.
    best = None
    for g in range(1,1<<t,2):
        for h in range(1<<t):
            branches=defaultdict(dict)
            for raw,mid,cin in product(range(1<<t),range(1<<t),range(2)):
                branches[raw^mid][((raw+g)^(mid+h+cin))&mask(t)]=(mid,cin)
            size=sum(map(len,branches.values()))
            if best is None or size>best[0]:best=(size,g,h,branches)
    size,g,h,branches=best
    stride=(1<<(n-1)) | (1<<q) | (h<<a) | g
    odd=0xbf58476d1ce4e5b9
    basis={}
    for j in range(n-k,n):
        v=undo(1<<j,b,n)&mask(q)
        while v:
            bit=v.bit_length()-1
            if bit not in basis:
                basis[bit]=v
                break
            v^=basis[bit]
    assert len(basis)==k
    def short_key(v):
        y=v*odd&mask(q)
        for bit,vec in sorted(basis.items(),reverse=True):
            if y&(1<<bit):y ^= vec
        return y
    incoming=Counter()
    for v in range(1<<p):
        for short_bottom,(mid_bottom,cin) in branches[v&mask(t)].items():
            mid0=(((v>>a)&mask(q)) & ~mask(s)) | mid_bottom
            low=((v^mid0)&mask(q)) | ((mask(a)^mask(q)) if cin else 0)
            mid=(v^low)&mask(a)
            top=((v>>a)^mid)&mask(s)
            u=low | (mid<<a) | (top<<(2*a))
            assert ((u^(u>>a))&mask(p))==v
            assert ((low+(stride&mask(a)))>>a)==cin
            nxt=(u+stride)&mask(n)
            short=nxt^(nxt>>a)
            assert short&mask(t)==short_bottom
            incoming[short_key(short)]+=1
    degrees=Counter()
    for choices in branches.values():degrees.update(choices.keys())
    inv=pow(odd,-1,1<<t)
    assert sum(incoming.values())==size*(1<<(p-t))
    assert all(count==(1<<(p-q+k))*degrees[(key*inv)&mask(t)] for key,count in incoming.items())
    return dict(n=n,k=k,q=q,t=t,prefix_edges=size,selected=sum(incoming.values()),
                short_keys=len(incoming),maximum_incoming=max(incoming.values()),
                allowed_upper=1<<(p-q+k+t))


if __name__=='__main__':
    print(json.dumps([prove_case(13,2,4),prove_case(20,2,7),prove_case(24,2,8)],indent=2))

