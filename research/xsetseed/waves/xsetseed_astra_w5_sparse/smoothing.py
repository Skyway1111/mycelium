from random import Random
import json


def certificate(n):
    a,b = (30*n+32)//64,(27*n+32)//64
    k,q = max(1,8*n//64),max(n-2*b,23*n//64)
    s1,s2 = n-k-b,n-k-2*b
    assert 0 <= s2 <= n-2*b <= q <= s1
    m = 1 << (n-k)
    B,H,V = 1 << (n-b-q),1 << (s1-q),1 << (n-a-q)
    W = 2*((1 << (n-a))-1)
    N = 1 << k
    rng=Random(7901+n)
    for _ in range(1024):
        I=rng.randrange(1,m,2)
        histogram=[0]*B
        for j in range(H):histogram[(I*j)%B]+=1
        # Count the H*V pairs Z,J reaching each middle-chunk residue.
        count=sum(histogram[(-j)%B] for j in range(V))
        minimum=count
        for pos in range(1,B):
            count+=histogram[pos]-histogram[(pos-V)%B]
            minimum=min(minimum,count)
        if 2*minimum*B < H*V:continue
        centers=sorted((I*((x<<s1)+(y<<s2)))%m for x in range(N) for y in range(N))
        assert len(set(centers))==N*N
        support=sum(min(W+1,(centers[(j+1)%len(centers)]-z)%m) for j,z in enumerate(centers))
        if 8*support < min(m,N*N*(W+1)):continue
        return dict(n=n,k=k,q=q,inverse=I,middle_mod=B,middle_choices=H,dither_choices=V,
                    middle_min=minimum,mean_numerator=H*V,mean_denominator=B,
                    interval_union=support,union_upper=min(m,N*N*(W+1)))
    raise ValueError((n,k,q))


if __name__ == '__main__':
    print(json.dumps([certificate(n) for n in [*range(12,25),64]],indent=2))

