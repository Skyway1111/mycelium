import json,random
from common import K,K1,ainv,instance,linear,basis
MASK=2**64-1
def verify(data,parities=None,B=None):
    parities=[MASK] if parities is None else parities
    extra={v.bit_length()-1:v for v in parities}
    D,d,ym,yn,wm,wf,xm,xn=(int(data[k],16) for k in ['D','delta','y_mask','y_negative','w_mask','w_fixed','x_mask','x_negative'])
    assert 0x9e3779b900000000<=D<0x9e3779b940000000 and K1*D&MASK==d
    assert (ym-2*yn)&MASK==d and ym^(ym>>27)==wm
    assert K*(wm-2*wf)&MASK==(xm-2*xn)&MASK
    piv={}
    def add(row,bit):
        while row:
            p=row.bit_length()-1
            if p not in piv:
                piv[p]=row,bit
                return
            r,b=piv[p]
            row^=r
            bit^=b
        assert bit==0
    for i in range(64):
        e=1<<i
        if ym&e:add((e^(e<<27)^(e<<54))&MASK,int(bool(yn&e)))
        if wm&e:add(e,int(bool(wf&e)))
    pm=sum(1<<p for p in piv)
    assert (pm|xm)>>63==0
    boundary=(pm&xm).bit_length()
    # Every higher constraint is triangular with a different pivot.
    prefix=[0]
    for i in range(boundary):
        nxt=[]
        for w in prefix:
            choices=(0,1)
            if i in piv:
                r,b=piv[i]
                choices=(((r&w).bit_count()%2^b),)
            for z in choices:
                u=w | z<<i
                if not ((xm & (K*u^xn))>>i&1):
                    nxt.append(u)
        prefix=nxt
    assert all(p>=boundary and not ((pm|xm)>>p&1) for p in extra)
    free=sum(i not in extra and not ((pm|xm)>>i&1) for i in range(boundary,64))
    total=len(prefix)<<free
    rng=random.Random(71)
    for check in range(128 if total else 0):
        w=rng.choice(prefix)
        for i in range(boundary,64):
            if i in piv:
                r,b=piv[i]
                z=b^((r&w).bit_count()&1)
            elif xm>>i&1:
                z=(xn^K*w)>>i&1
            elif i in extra:
                z=(((K*w&MASK)^xm)&extra[i]).bit_count()&1
            else:
                z=rng.randrange(2)
            w|=z<<i
        y=ainv(w,27,64)
        yh=(y+d)&MASK
        xl=K*w&MASK;xh=K*(yh^(yh>>27))&MASK
        assert linear(parities,xh)==0 and xl^xh==xm and yh==y^ym
        if B is not None:assert xl^linear(B,xh)==xm
    return data | dict(pivot_mask=hex(pm),overlap=hex(pm&xm),exact_low_width=boundary,valid_low_prefixes=len(prefix),
                upper_free_bits_after_parity=free,certified_distinct_solutions=total,verified_constructions=min(128,total))
if __name__=='__main__':
    print(json.dumps([verify(json.loads(line)) for line in open('trail.jsonl')],indent=2))

