"""Two prefix syndromes on groups of seeds sharing both low first-round words."""
from collections import defaultdict
from random import Random
import argparse
import numpy as np
from adaptive import Elim, band, lin, mix, pos, shifts
from audit import U64, domain, forward, matrix, table, vmul
from verify import oracle


def windows(n,r,R=None):
    w=(n-r)//2
    cols=[1 << j for j in range(n)] if R is None else matrix(n,R,'same')[0]
    right=[cols[j]^cols[w+j] if j<r else cols[r+(j-r+w)%(n-r)] for j in range(n)]
    return cols,right


def runs(n,a,p):
    labels=[int(j%a<p) for j in range(n)]
    cuts=[0]+[j for j in range(1,n) if labels[j]!=labels[j-1]]+[n]
    return [(lo,hi,labels[lo]) for lo,hi in zip(cuts,cuts[1:])]


def local_records(n,k1,G,pieces,who,carry,base,free):
    a,_=shifts(n)
    owned=sum(band(lo,hi) for lo,hi,w in pieces if w==who)
    for x in domain(base&owned,free&owned):
        other=np.zeros_like(x)
        valid=np.ones(x.shape,dtype=bool)
        for j,(lo,hi,w) in enumerate(pieces):
            if w!=who:continue
            digit=(1 << (hi-lo))-1
            total=((x >> lo)&U64(digit))+U64(((G >> lo)&digit)+((carry >> j)&1))
            other|=(total & U64(digit)) << lo
            if hi<n:
                valid &= (total >> (hi-lo))==((carry >> (j+1))&1)
        x,other=x[valid],other[valid]
        yield x, (x^(x>>a))*U64(k1), (other^(other>>a))*U64(k1)


def prefix(n,p,left,right,target):
    elim=Elim(left[p:]+right[p:])
    cols=[elim.reduce(v)[0] for v in left[:p]+right[:p]]
    quotient=Elim(cols)
    missing,code=quotient.reduce(elim.reduce(target)[0])
    assert not missing
    return [(v% (1 << p),v >> p) for v in quotient.lifts(code)]


def grouped(n,k1,k2,G,left,right,target,p,h,counts,base=0,free=None):
    a,b=shifts(n)
    mask=(1 << n)-1
    if free is None:free=mask
    assert base&free==0 and 0<=h<=n-2*a and n-2*a<=p<=a and p<=n-b-h
    e=n-b-h
    q=Elim(left[e:]+right[e:])
    lt,rt=table([q.reduce(x)[0] for x in left[:e]]),table([q.reduce(x)[0] for x in right[:e]])
    qt=q.reduce(target)[0]
    full_l,full_r=table(left),table(right)
    P=1 << p
    wm=P-1
    inv=pow(k2,-1,P)
    legal=[(inv*x%P,inv*y%P) for x,y in prefix(n,p,left,right,target)]
    pieces=runs(n,a,p)
    lowfirst=(1 << (n-h))-1
    for ci in range(1 << (len(pieces)-1)):
        carry=ci << 1
        B=[];tags=[]
        for block,l,r in local_records(n,k1,G,pieces,0,carry,base,free):
            B.append(block)
            tags.append(((l >> b)&U64(wm)) | (((r >> b)&U64(wm)) << p))
        B=np.concatenate(B); tags=np.concatenate(tags)
        if not len(B):continue
        order=tags.argsort(kind='stable');B=B[order];tags=tags[order]
        boundaries=np.r_[0,np.flatnonzero(tags[1:]!=tags[:-1])+1,len(B)]
        bins={int(tags[i]):B[i:j] for i,j in zip(boundaries,boundaries[1:])}
        groups=defaultdict(list)
        for block,l,r in local_records(n,k1,G,pieces,1,carry,base,free):
            for x,y,z in zip(block,l,r):
                groups[int(y)&lowfirst,int(z)&lowfirst].append(int(x))
        counts[0]+=sum(map(len,groups.values()));counts[1]+=len(groups)
        for (l,r),members in groups.items():
            probes=set()
            for xl,xh in legal:
                ll=((xl^(l&wm))-(l>>b))&wm
                rr=((xh^(r&wm))-(r>>b))&wm
                for cl in (0,1):
                    for cr in (0,1):
                        probes.add(((ll-cl)&wm)|(((rr-cr)&wm)<<p))
            for key in probes & bins.keys() if len(bins)<len(probes) else probes:
                items=bins.get(key)
                if items is None:continue
                raw=items|U64(members[0])
                x=forward(raw,n,k1,k2)[0];y=forward(raw+U64(G),n,k1,k2)[0]
                counts[2]+=len(items)
                passed=items[(vmul(x,lt)^vmul(y,rt))==U64(qt)]
                counts[3]+=len(passed)*len(members)
                if not len(passed):continue
                for m in members:
                    uu=passed|U64(m)
                    x=forward(uu,n,k1,k2)[0];y=forward(uu+U64(G),n,k1,k2)[0]
                    yield from map(int,uu[(vmul(x,full_l)^vmul(y,full_r))==U64(target)])


def test(n):
    R=Random(0x18CDE0+n)
    a,b=shifts(n);N=1 << n
    for case in range(2):
        p=max(1,n-2*a,round(7.5*n/64)) if n<64 else 6
        h=min(n-2*a,(2 if case==0 else 4))
        left,right=windows(n,p,R)
        k1,k2,G=R.getrandbits(n)|1,R.getrandbits(n)|1,R.getrandbits(n)
        if case==1:
            # Exact additional controls: a sparse carry pattern, and singular observation halves.
            G=sum(1 << j for j in range(n) if j%a>=p)
            if n!=64:
                left,right=matrix(n,R,'split')
        if n==64:
            bottom=n-2*a
            triple=band(bottom-h,bottom)
            triple|=triple<<a | triple<<(2*a)
            free=triple|sum(1 << j for j in R.sample(list(pos((N-1)^triple)),18-triple.bit_count()))
        else:free=N-1
        base=R.getrandbits(n)&~free
        u=base|(R.getrandbits(n)&free)
        target=lin(left,mix(u,n,k1,k2))^lin(right,mix(u+G,n,k1,k2))
        if case==1 and n%2:target^=1
        ref=oracle(n,k1,k2,G,left,right,target,base,free)
        counts=[0]*4
        ans=sorted(grouped(n,k1,k2,G,left,right,target,p,h,counts,base,free))
        assert ans==ref,(n,case,ref[:5],ans[:5])
        print(n,case,p,h,1 << free.bit_count(),*counts,len(ans),sep=',',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('widths',nargs='*',type=int)
    for n in p.parse_args().widths or [*range(12,25),64]:test(n)
