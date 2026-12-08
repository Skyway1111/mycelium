"""Use the optimal endpoint cover with 24-bit blocks on the uniform physical digit."""
from shared import band, inverse_mixer, mix, shifts
from paired_spectrum import chart
from digit_spectrum import translated
from rotation import subsets


def report(n,d,k1,k2,left,right,target,counts):
    N=1<<n
    a,b=shifts(n)
    i,s=n-2*a,n-a+d
    q,m=s-b,n-s
    p=((k1-1)&-(k1-1)).bit_length()-1 if k1!=1 else n
    assert p>=b
    G,base,raw=chart(n,d,k1)
    inverse=inverse_mixer(n,k1,k2)
    for L in range(1,m+1):
        k=max(0,q+L-i-p)
        cut=i+k
        labels=band(i,cut)|(raw & ~((1<<min(q,b))-1))
        tops=[(1<<(L-1))-1]
        if L==m:
            tops.append((1<<L)-1)
        for code in subsets(labels):
            u=base|code
            y=k1*(u^(u>>a))&(N-1)
            low=mix(u,n,k1,k2)% (1<<cut)
            for theta in tops:
                W=((y>>q)^theta)% (1<<L)
                D=k2*((1<<s)+(((1<<L)-1-2*W)<<q))&(N-1)
                for x in translated(n,left,right,target,D,cut,low,i+p+1 if k else cut,k,counts,24):
                    v=inverse(x)
                    if v&~raw!=base or v&labels!=code or (mix(v+G,n,k1,k2)-x)&(N-1)!=D:
                        continue
                    yl=k1*(v^(v>>a))&(N-1)
                    if ((yl^((yl+(1<<s))%N))>>s).bit_length()==L and (yl>>s)% (1<<L)==theta:
                        yield v
