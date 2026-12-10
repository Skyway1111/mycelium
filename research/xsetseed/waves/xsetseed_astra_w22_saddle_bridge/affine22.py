"""Paired carry trace under an XOR pin on each edge, a separate affine chart."""
from shared import band, inverse_mixer, lin, mix, shifts
from prior import invshift
from digit_spectrum import translated


def chart(n,d,k1,pin=0):
    a,b=shifts(n)
    i,j=n-2*a,n-a
    s=j+d
    m=n-s
    N=1<<n
    top=((1<<m)-1-pow(k1,-1,1<<m))//2
    assert 0<=pin<1<<d
    base=invshift((top<<s)|(pin<<i),a,n)
    sites=band(i,i+d)|band(j,j+d)
    ones=N-1-sites
    return (ones-2*(base&ones))%N,base,[invshift(1<<(j+k),a,n) for k in range(d)]


def report(n,d,k1,k2,left,right,target,counts,pin=0):
    a,b=shifts(n)
    N=1<<n
    j=n-a
    s=j+d
    m,q=n-s,s-b
    bottom=j-b
    G,base,dirs=chart(n,d,k1,pin)
    inv=inverse_mixer(n,k1,k2)
    for L in range(1,m+1):
        k=max(0,q+L-j)
        r=bottom+k
        for code in range(1<<k):
            u0=base^lin(dirs,code)
            y=k1*(u0^(u0>>a))%N
            low=mix(u0,n,k1,k2)% (1<<r)
            tops=[(1<<(L-1))-1]
            if L==m:
                tops.append((1<<L)-1)
            for theta in tops:
                W=((y>>q)^theta)% (1<<L)
                D=k2*((1<<s)+(((1<<L)-1-2*W)<<q))%N
                for x in translated(n,left,right,target,D,r,low,j+1 if k else r,k,counts,24):
                    u=inv(x)
                    v=u^(u>>a)
                    if (v^((base^(base>>a))))&~band(j,s) or (v>>j)% (1<<k)!=code:
                        continue
                    yl=k1*v%N
                    if (yl>>s)% (1<<L)!=theta or ((yl^((yl+(1<<s))%N))>>s).bit_length()!=L:
                        continue
                    if (mix(u+G,n,k1,k2)-x)%N==D:
                        yield u
