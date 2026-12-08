"""Prescribed final translations from short first-product digit spectra."""
from prior import band, inverse_mixer, mix, shifts


def chart(n,d,k1):
    """Pin the original paired chains to realize a pure first-shift interval."""
    a,b = shifts(n)
    N = 1<<n
    i,s = n-2*a,n-a+d
    m = n-s
    raw = band(i,i+d)
    B = (N-1)^raw^(raw<<a)
    top = ((1<<m)-1-pow(k1,-1,1<<m))//2
    from prior import invshift
    base = invshift(top<<s,a,n)
    # The inverse may have a fixed offset in the selected free digit.
    base &= ~raw
    G = (B-2*(base&B)) % N
    return G,base,raw


def report(n,d,k1,k2,G,base,free,left,right,target,counts,precision):
    N = 1<<n
    mask=N-1
    a,b=shifts(n)
    s=n-a+d
    m=n-s
    q=s-b
    i=n-2*a
    assert free==band(i,i+d) and (k1-1)%(1<<precision)==0
    assert i+d<=min(q,b)+1 and precision>=b
    true=(k1-1)&mask
    prec=(true&-true).bit_length()-1 if true else n
    from rotation import subsets
    from digit_spectrum import translated
    invert=inverse_mixer(n,k1,k2)
    # The one-site endpoint correction occurs only at rounded small widths.
    highmask=free&~((1<<min(q,b))-1)
    for L in range(1,m+1):
        k=max(0,q+L-i-prec)
        cut=i+k
        assert k<=d and i+prec+k>=max(q+L,b+cut)
        labels=band(i,cut)|highmask
        tops=[(1<<(L-1))-1]
        if L==m:
            tops.append((1<<L)-1)
        for code in subsets(labels):
            u0=base|code
            y0=k1*(u0^(u0>>a))&mask
            low=mix(u0,n,k1,k2)% (1<<cut)
            for top in tops:
                W=((y0>>q)^top)% (1<<L)
                delta=(1<<L)-1-2*W
                D=k2*((1<<s)+(delta<<q))&mask
                lo=i+prec+1 if k else cut
                for x in translated(n,left,right,target,D,cut,low,lo,k,counts):
                    u=invert(x)
                    if u&~free!=base or u&labels!=code or (mix(u+G,n,k1,k2)-x)&mask!=D:
                        continue
                    y=k1*(u^(u>>a))&mask
                    if ((y^((y+(1<<s))&mask))>>s).bit_length()==L and (y>>s)% (1<<L)==top:
                        yield u
