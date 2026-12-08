"""Fold exact low first-product digits into an exterior of the carry reporter."""
from common import Elim, band, lin, mix, pos, shifts, translation


def report(n,k1,k2,G,base,free,p,z,left,right,target,counts):
    a,b=shifts(n)
    N=1<<n
    assert (k1-1)%(1<<p)==0 and p+z<=n
    diff=(k2-1)%N
    precision=(diff&-diff).bit_length()-1 if diff else n
    proj=Elim(left[precision:]+right[precision:])
    def columns(side):
        return [proj.reduce(lin(side,(1<<i)^((1<<i)>>b)))[0] for i in range(n)]
    l,r=columns(left),columns(right)
    v0=base^(base>>a)
    other=(base+G)%(1<<n)
    v1=other^(other>>a)
    sites=list(pos(free))
    raw=[1<<j for j in sites]
    change=[v^(v>>a) for v in raw]
    assert all(v&~(v0^v1)==0 for v in change)
    assert all(not (x&y) for i,x in enumerate(change) for y in change[:i])
    low=(1<<p)-1
    mid=(1<<z)-1
    # The nominal upper digit is fixed and its correction only sees low z bits.
    assert all(not (x&band(p,p+z)) for x in change)
    ids=[i for i,x in enumerate(change) if x&mid]
    tail=[i for i,x in enumerate(change) if not x&mid]
    outer_raw=[raw[i] for i in ids]
    tail_raw=[raw[i] for i in tail]
    D=(-1-k1*(v0+v1))%(1<<n)
    projected=proj.reduce(target)[0]^lin(r,N-1)^lin(l,v0&low)^lin(r,(~v1)&low)
    rawcols=[lin(l,c&low)^lin(r,c&low) for c in change]
    outer_cols=[rawcols[i] for i in ids]
    left_digit,right_digit=l[p:p+z],r[p:p+z]
    # Exterior codes carry their own nonlinear projected syndrome as extra fixed bits.
    rank=n-len(proj.order)
    tailn=len(tail)
    width=tailn+n-p-z
    unit=(1<<n)-1
    groups={}
    lowmask=(1<<(p+z))-1
    for code in range(1<<len(ids)):
        u=base^lin(outer_raw,code)
        y=k1*(u^(u>>a))&unit
        ml=(y>>p)&mid
        exterior=lin(outer_cols,code)^lin(left_digit,ml)
        # Unknown low-index tail directions can affect the carry at p+z only
        # via the low p bits. Enumerate both seams and validate the physical one.
        for cp in (0,1):
            mr=(ml+(D>>p)+cp)&mid
            ca=(ml+((D>>p)&mid)+cp)>>z
            synd=exterior^lin(right_digit,mr)
            label=code|(synd<<len(ids))
            groups.setdefault((cp,ca),[]).append((label,0))
    # The low external coordinates contain the raw code and an n-bit projected residual.
    ext=len(ids)+n
    leftcols=[0]*len(ids)+[1<<i for i in range(n)]+[rawcols[i] for i in tail]+l[p+z:]
    rightcols=[0]*(ext+tailn)+r[p+z:]
    for (cp,ca),labels in groups.items():
        step=(((D>>(p+z))+ca)<<(ext+tailn))%(1<<(ext+width))
        for x in translation(ext+width,leftcols,rightcols,projected,step,ext,width,labels,rank,counts):
            pre=x% (1<<len(ids))
            rest=(x>>ext)%(1<<tailn)
            u=base^lin(outer_raw,pre)^lin(tail_raw,rest)
            y=k1*(u^(u>>a))&unit
            if ((y&low)+(D&low))>>p!=cp or ((y&lowmask)+(D&lowmask))>>(p+z)!=ca:
                continue
            if y>>(p+z)!=x>>(ext+tailn):
                continue
            if lin(left,mix(u,n,k1,k2))^lin(right,mix(u+G,n,k1,k2))==target:
                yield u
