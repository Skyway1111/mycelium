import json
import random


def inv(x,b):
    while x>>b:
        x ^= x>>b
        b*=2
    return x


def audit(n):
    a,b,k=(30*n+32)//64,(27*n+32)//64,n//2
    B,L,mask=1<<a,1<<k,(1<<n)-1
    step=B*(B-1)+1
    bases=[]
    for H in (1<<(2*b),(1<<(2*b))+L):
        R=(H+B*B-L)&mask
        bases.append(tuple(inv((z^(z>>b))&~(L-1),b) for z in (H,R)))
    rng=random.Random(7129+n)
    total=bad=0
    if n<=18:
        pairs=((l,h) for l in range(L) for h in range(L))
    else:
        pairs=((rng.randrange(L),rng.randrange(L)) for _ in range(8192))
    for l,h in pairs:
        dl,dh=inv(l,b),inv(h,b)
        j=(dl^dh^bases[0][0]^bases[0][1])&1
        left,right=bases[j][0]^dl,bases[j][1]^dh
        assert ((right-left)&1)==0
        v=((B*B-2-(right-left))&mask)//2
        i,t=v%B,v//B
        total+=1
        if i==B-1:
            bad+=1
            continue
        assert v < (1<<(n-a))
        u=i+B*B*t
        u2=(u+step)&mask
        # Reverse the construction to exercise the negative odd stride too.
        assert (u2-step)&mask==u
        off=((u^(u>>a))-(u2^(u2>>a)))&mask
        assert (((1+(1<<(n-1)))*off)&mask)==((left-right)&mask)
        assert ((left^(left>>b))&(L-1),(right^(right>>b))&(L-1))==(l,h)
    if n<=18:
        assert bad*(1<<min(k,a+1))<=2*total
    return dict(n=n,all_pairs=n<=18,pairs=total,witnessed=total-bad,excluded_by_single_hole_test=bad,
                negative_stride=hex((-step)&mask))


if __name__=='__main__':
    for n in [*range(12,29),64]:
        print(json.dumps(audit(n)))
