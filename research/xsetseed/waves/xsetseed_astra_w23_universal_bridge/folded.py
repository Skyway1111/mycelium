"""Two records with a partially traced blind strip on the original folded cube."""
from collections import defaultdict
from primitives import Elim, band, gray, lin, pos, shifts
from folded22 import chart


def report(n,k1,k2,p,z,l,left,right,target,counts):
    a,b=shifts(n)
    N=1<<n
    mask=N-1
    G,free=chart(n)
    P=p+z
    top=min(n,max(P,p+b))
    # At canonical cuts p+b > P, and the top strip projects into [p,n-b).
    j=n-top
    blind=band(p,min(P,n-b))
    seam=min(P,max(p,n-b))
    assert not blind or (p+b>=P and j==seam-p)
    assert 0<=l<=j and (not blind or p+l<=seam)
    assert (k1-1)%(1<<p)==(k2-1)%(1<<p)==0 and P<=n
    assert p>=free.bit_length() and b+z<=P
    outer=free&(((1<<z)-1)|band(b,b+z))
    small=free&(((1<<l)-1)|band(b,b+l))
    assert not small&~outer
    tail=free^outer
    ext=[1<<i for i in pos(outer)]
    inner=[1<<i for i in pos(tail)]
    early=[1<<i for i in pos(small)]
    row=Elim(left[P:]+right[P:])
    def project(x):
        return row.reduce(x)[0]
    gap=band(p+l,seam) if p+l<seam else 0
    def side(cols,y):
        return project(lin(cols,(y^(y>>b))&~gap))
    # Use spare space on the top record for the start of the middle strip.
    exact=min(top-P,max(0,len(ext)-l-len(early)))
    mid=P+exact
    # Interior raw and shifted high-product columns coincide in the physical
    # prefixes. Keep one pair of visible bits and decode the raw value on a hit.
    overlap=tail & (band(mid,top)>>b) if p>b else 0
    kept=[y for y in inner if not y&overlap]
    directions=[side(left,y)^side(right,y) for y in kept]
    for q in range(mid,top):
        directions.extend([side(left,1<<q),side(right,1<<q)])
    gap_start=len(directions)
    for i in pos(gap):
        directions.extend([project(left[i]),project(right[i])])
    elim=Elim(directions)
    goal=project(target)
    ysum=k1*(G^(G>>a))&mask
    step=(-1-ysum)&mask
    correction=k2-1
    def first(seed):
        u=(G+seed)&mask
        return k1*seed&mask,k1*(u^(u>>a))&mask
    def addfix(cols,w,add,lo,hi,c):
        size=(1<<(hi-lo))-1
        s=(w>>lo)&size
        summed=s+((add>>lo)&size)+c
        return project(lin(cols,((s^summed)&size)<<lo)),summed>>(hi-lo)
    for carrytop in (0,1):
        for carryP in (0,1):
            bykey=defaultdict(list)
            for _,seed in gray(ext):
                yl,yr=first(seed)
                yl0,yr0=yl% (1<<P),yr% (1<<P)
                base=side(left,yl0)^side(right,yr0)
                w0,w1=yl^(yl>>b),yr^(yr>>b)
                for cl in ((0,1) if blind else (0,)):
                    for cr in ((0,1) if blind else (0,)):
                        xl,_=addfix(left,w0,correction*w0,seam,P,cl)
                        xr,_=addfix(right,w1,correction*w1,seam,P,cr)
                        key,code=elim.reduce(goal^base^xl^xr)
                        bykey[seed&small,cl,cr,key].append((seed,code))
                        counts[0]+=1
            for _,raw0 in gray(early):
                yl,yr=first(raw0)
                for hi in range(1<<l):
                    hiR=(~(hi+(step>>top)+carrytop))% (1<<l)
                    words=(yl% (1<<P)|(hi<<top),yr% (1<<P)|(hiR<<top))
                    extra=side(left,hi<<top)^side(right,hiR<<top)
                    carries=[]
                    for cols,y in zip((left,right),words):
                        w=y^(y>>b)
                        # The correction reads the traced low pre-final bits.
                        fix,carry=addfix(cols,w,correction*w,p,min(p+l,seam),0)
                        extra^=fix
                        carries.append(carry)
                    for raw_mid in range(1<<exact):
                        right_mid=(~(raw_mid+(step>>P)+carryP))% (1<<exact)
                        qval=extra^side(left,raw_mid<<P)^side(right,right_mid<<P)
                        key,code=elim.reduce(qval)
                        counts[1]+=1
                        exits=((cl,cr) for cl in (0,1) for cr in (0,1)) if gap else [carries]
                        matches=((cl,cr,sr,other) for cl,cr in exits
                                 for sr,other in bykey.get((raw0,cl,cr,key),()))
                        for cl,cr,sr,other in matches:
                            for lift in elim.lifts(code^other):
                                counts[2]+=1
                                seed=sr^lin(kept,lift% (1<<len(kept)))
                                # Each absorbed raw bit toggles both left and right.
                                # Its encoded left high bit is y[i+b] XOR raw[i].
                                for bit in pos(overlap):
                                    slot=bit+b-mid
                                    merged=(lift>>(len(kept)+2*slot))&1
                                    from_low=(k1*seed>>(bit+b))&1
                                    seed |= (merged^from_low)<<bit
                                y0,y1=first(seed)
                                if (y0>>top)% (1<<l)!=hi or (y0>>P)% (1<<exact)!=raw_mid:
                                    continue
                                if any(((y0% (1<<at))+(step% (1<<at)))>>at!=c for at,c in ((top,carrytop),(P,carryP))):
                                    continue
                                # Several relaxed high-digit lifts may share one raw seed.
                                mergedraw=(seed&overlap)<<b
                                left_y,right_y=y0^mergedraw,y1^mergedraw
                                if any((lift>>(len(kept)+2*j0))&3!=(((left_y>>i)&1)|(((right_y>>i)&1)<<1))
                                       for j0,i in enumerate(range(mid,top))):
                                    continue
                                w0,w1=y0^(y0>>b),y1^(y1>>b)
                                if gap:
                                    low=(1<<seam)-1
                                    if tuple(((w&low)+((correction*w)&low))>>seam for w in (w0,w1))!=(cl,cr):
                                        continue
                                    if any((lift>>(gap_start+2*idx))&3!=
                                           (((k2*w0>>i)&1)|(((k2*w1>>i)&1)<<1))
                                           for idx,i in enumerate(pos(gap))):
                                        continue
                                if lin(left,k2*w0&mask)^lin(right,k2*w1&mask)==target:
                                    yield seed
