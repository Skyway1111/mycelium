"""Prescribed final translations on the original two-band folded cube."""
from shared import band, inverse_mixer, lin, mix, pos, saddle_dimension, shifts
from common import translation


def chart(n):
    a,b=shifts(n)
    d=saddle_dimension(n)
    s0=n-a-b
    c=max(0,(d-(b-s0)+1)//2)
    free=band(0,c)|band(s0,s0+d-c)
    return ((1<<n)-1)^free,free


def report(n,k1,k2,left,right,target,counts):
    a,b=shifts(n)
    N=1<<n
    mask=N-1
    G,free=chart(n)
    assert free < 1<<a
    p=min(n,((k1-1)&-(k1-1)).bit_length()-1) if k1!=1 else n
    e=n-p
    assert p >= free.bit_length()
    # The labelled bits determine the entire first-multiplier correction.
    outer=free&((1<<e)-1)
    # If a translated correction can meet a free site, give that site to the label.
    outer |= free & (band(p,n)>>b)
    # Make the shared low prefix absolute, including the short second copy.
    outer |= free & (band(0,e)<<b)
    inner=free^outer
    def middle(u):
        u &= mask
        y=k1*(u^(u>>a))&mask
        return y^(y>>b)
    # At fixed exterior the two branch words vary by identical XOR directions.
    # Only positions where the physical branch constants differ must be frozen.
    delta=middle(0)^middle(G)
    for i in pos(inner):
        v=(1<<i)^((1<<i)>>b)
        if v&delta:
            outer |= 1<<i
    inner=free^outer
    var=inner|(inner>>b)
    prefix=(var&-var).bit_length()-1 if var else n
    labels=[1<<i for i in pos(outer)]
    invert=inverse_mixer(n,k1,k2)
    for code in range(1<<len(labels)):
        u0=lin(labels,code)
        l,r=middle(u0),middle(u0+G)
        assert (l^r)&var==0
        D=k2*(r-l)&mask
        fixed=k2*l% (1<<prefix)
        # Both low words need not coincide on rounded small controls. Strip their
        # fixed prefixes and propagate their actual carry into the upper equation.
        right0=(fixed+D)%(1<<prefix)
        add=((fixed+D)>>prefix)%(1<<(n-prefix))
        t=target^lin(left,fixed)^lin(right,right0)
        for top in translation(n-prefix,left[prefix:],right[prefix:],t,add,0,n-prefix,[(0,0)],n,counts):
            x=fixed|(top<<prefix)
            u=invert(x)
            if u&~free or u&outer!=u0:
                continue
            if (mix(u+G,n,k1,k2)-x)&mask==D:
                yield u
