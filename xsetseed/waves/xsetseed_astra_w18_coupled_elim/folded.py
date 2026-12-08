"""Adaptive middle-word translation after folding the known low multiplier bits."""
import argparse
from random import Random
from adaptive import Elim, lin, mix, pos, shifts, signed_mask, translation
from audit import matrix
from verify import oracle


def folded(n,k1,k2,G,base,free,p,left,right,target,counts):
    a,b=shifts(n);N=1 << n;mask=N-1;low=(1 << p)-1
    assert k1%(1 << p)==1
    correction=(k2-1)&mask
    k=n if not correction else (correction&-correction).bit_length()-1
    quotient=Elim(left[k:]+right[k:])
    def project(cols):
        return [quotient.reduce(lin(cols,(1 << j)^((1 << j)>>b)))[0] for j in range(n)]
    l,r=project(left),project(right)
    ix=list(pos(free));d=len(ix)
    v0=base^(base>>a);other=(base+G)&mask;v1=other^(other>>a)
    dirs=[(1 << j)^((1 << j)>>a) for j in ix]
    assert all(v&~(v0^v1)==0 for v in dirs)
    assert all(x&y==0 for i,x in enumerate(dirs) for y in dirs[:i])
    D=(-1-k1*(v0+v1))&mask
    t=quotient.reduce(target)[0]^lin(r,mask)^lin(l,v0&low)^lin(r,(~v1)&low)
    lc=[lin(l,v&low)^lin(r,v&low) for v in dirs]+l[p:]
    rc=[0]*d+r[p:];size=d+n-p
    for ci in (0,1):
        diff=(((D >> p)+ci) << d)%(1 << size)
        for word in translation(size,lc,rc,t,diff,0,size,[(0,0)],n-len(quotient.order),counts):
            raw=base^lin([1 << j for j in ix],word% (1 << d))
            y=k1*(raw^(raw>>a))&mask
            if y>>p!=word>>d or ((y&low)+(D&low))>>p!=ci:continue
            if lin(left,mix(raw,n,k1,k2))^lin(right,mix(raw+G,n,k1,k2))==target:yield raw


def test(n):
    R=Random(0x18F0+n);a,b=shifts(n);N=1 << n;mask=N-1
    for case in (0,1):
        d=round(.313983468*n);p=n//2
        if case==0:
            _,_,free,_=signed_mask(n,0,1)
            base=R.getrandbits(n)&~free
        else:
            free=(1 << d)-1
            S=R.getrandbits(a)&~free
            base=S|(S<<a)
        G=((mask^free)-2*base)&mask
        k1=1+((R.getrandbits(n-p)|1) << p)
        t2=max(1,round(5*n/64));k2=1+((R.getrandbits(t2)|1) << (n-t2))
        left,right=matrix(n,R,'full' if case else 'split')
        u=base|(R.getrandbits(n)&free)
        target=lin(left,mix(u,n,k1,k2))^lin(right,mix(u+G,n,k1,k2))
        if case and n%2:target^=1
        ref=oracle(n,k1,k2,G,left,right,target,base,free)
        counts=[0]*3
        got=sorted(folded(n,k1,k2,G,base,free,p,left,right,target,counts))
        assert got==ref,(n,case,got[:3],ref[:3])
        print(n,case,1 << free.bit_count(),*counts,len(ref),sep=',',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('widths',nargs='*',type=int)
    for n in ap.parse_args().widths or [*range(12,25),64]:test(n)
