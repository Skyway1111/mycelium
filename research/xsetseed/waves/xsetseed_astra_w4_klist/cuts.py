"""Check the half-density certificate for every unbalanced rectangular rank-n cut."""
import json
import random


def audit(n):
    a,b=(30*n+32)//64,(27*n+32)//64
    B=1<<a
    P=1<<(n-a)
    mask=(1<<n)-1
    top=1<<(n-1)
    stride=B*(B-1)
    rng=random.Random(0xd22a0+n)
    counts=[]
    def raw_diff(j):
        u=(j%B)+(j//B)*B*B
        other=(u+stride)&mask
        return ((other^(other>>a))-(u^(u>>a)))&mask
    for s in range(n//2+1):
        L=1<<s
        y=rng.getrandbits(n)
        start=y-top-(B*B-1)
        base=((start+L-1)//L)*L
        seen=set()
        trials=L if n<=28 else min(L,1024)
        for t in range(trials):
            low=t if trials==L else rng.randrange(L)
            z=base+low
            if s==0:
                z=start
            if (z-start)%2:
                continue
            j=(z-start)//2
            assert 0<=j<P
            yl=z&mask
            assert ((y-yl)&mask)==(((1+top)*raw_diff(j))&mask)
            key=(yl^(yl>>b))&(L-1)
            if trials==L:
                assert key not in seen
            seen.add(key)
        if trials==L:
            assert len(seen)==max(1,L//2)
        counts.append(dict(smaller=s,full_aligned_block=(trials==L),different_witnessed_keys=len(seen)))
    return dict(n=n,cuts=counts)


if __name__=='__main__':
    for n in [*range(12,29),64]:
        print(json.dumps(audit(n)))
