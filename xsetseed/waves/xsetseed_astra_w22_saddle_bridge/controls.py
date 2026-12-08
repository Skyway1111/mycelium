"""Independent planted two-answer cases and native 24-bit digit cell checks."""
from random import Random
from shared import Elim, band, domain, forward, lin, mix, oracle, saddle_dimension, shifts, table, U64, vmul
from digit_spectrum import cover
from hull import digit_hull
import affine22
import balanced
import folded22
import long_runs
import spectrum22


def ensure_two(n,k1,k2,G,u,v,rng):
    # The left identity makes M surjective. Force the two physical syndromes to agree.
    L=[1<<i for i in range(n)]
    H=[rng.getrandbits(n) for _ in range(n)]
    xl,yl=mix(u,n,k1,k2),mix(v,n,k1,k2)
    xh,yh=mix(u+G,n,k1,k2),mix(v+G,n,k1,k2)
    diff=xh^yh
    j=(diff&-diff).bit_length()-1
    H[j]^=lin(H,diff)^xl^yl
    return L,H,xl^lin(H,xh)


def compare(n,name,k1,k2,G,base,free,report,rng,aff=None):
    pts=list(range(len(aff))) if aff else [j for j in range(n) if free>>j&1]
    change=aff[1] if aff else (1<<pts[-1])|(1<<pts[0])
    L,H,t=ensure_two(n,k1,k2,G,base,base^change,rng)
    if aff:
        lt,rt=table(L),table(H)
        a,b=shifts(n)
        ref=[]
        for high in domain(0,free):
            us=U64(base)^high^(high>>U64(a))
            xl,_=forward(us,n,k1,k2)
            xh,_=forward(us+U64(G),n,k1,k2)
            ref.extend(map(int,us[(vmul(xl,lt)^vmul(xh,rt))==U64(t)]))
        ref.sort()
    else:
        ref=oracle(n,k1,k2,G,L,H,t,base,free)
    counts=[0,0,0]
    got=sorted(report(L,H,t,counts))
    assert got==ref and len(ref)>=2,(n,name,got[:10],ref[:10])
    print(n,name,1<<len(pts),len(got),*counts,sep=',',flush=True)


def cells():
    rng=Random(3886)
    samples=0
    def walk(b,d,x,c):
        val=x+d+c
        co=val>>b
        _,k=cover(b,d,c,co)
        if k:
            mask=(1<<k)-1
            mid=walk(k,d&mask,x&mask,c)
            assert walk(b-k,d>>k,x>>k,mid)==co
        else:
            origin,dirs=digit_hull(b,d,c,co)
            pair=x|((val% (1<<b))<<b)
            assert not Elim(dirs).reduce(pair^origin)[0]
        return co
    for b in (14,16,18,20,24):
        Q=1<<b
        for d in (0,Q-1,Q//3,*[rng.randrange(Q) for _ in range(6)]):
            for c in (0,1):
                for x in (0,Q-1,*[rng.randrange(Q) for _ in range(6)]):
                    assert walk(b,d,x,c)==(x+d+c)>>b
                    samples+=1
    print('large digit physical point and seam assertions',samples,flush=True)


def main(n):
    rng=Random(642212+n)
    d=saddle_dimension(n)
    a,b=shifts(n)
    G,free=folded22.chart(n)
    k1=1|((rng.getrandbits(n)|1)<<(n-max(1,(9*n+32)//64)))% (1<<n)
    k2=rng.getrandbits(n)|1
    compare(n,'folded-two',k1,k2,G,0,free,lambda *x:folded22.report(n,k1,k2,*x),rng)
    p=max(b,free.bit_length(),(28*n+32)//64)
    z=(18*n+32)//64
    k1=1|((rng.getrandbits(n-p)|1)<<p)
    k2=1|((rng.getrandbits(n-p)|1)<<p)
    compare(n,'balanced-two',k1,k2,G,0,free,lambda *x:balanced.report(n,k1,k2,p,z,*x),rng)
    p=max(b,(31*n+32)//64)
    k1=1|((rng.getrandbits(n-p)|1)<<p)
    k2=rng.getrandbits(n)|1
    G,base,free=spectrum22.chart(n,d,k1)
    compare(n,'spectrum-two',k1,k2,G,base,free,lambda *x:spectrum22.report(n,d,k1,k2,*x),rng)
    k1=rng.getrandbits(n)|1
    pin=rng.getrandbits(d)
    G,base,dirs=affine22.chart(n,d,k1,pin)
    compare(n,'affine-two',k1,k2,G,base,band(n-a,n-a+d),
            lambda *x:affine22.report(n,d,k1,k2,*x,pin),rng,dirs)
    ell=min(a-d-1,(9*n+32)//64)
    p=min(b,max(a-d,(21*n+32)//64))
    k2=1|((rng.getrandbits(n-p)|1)<<p)
    plan=long_runs.strategy(n,d,k1,ell)
    G,base,free,*_=plan
    compare(n,'runs-two',k1,k2,G,base,free,lambda L,H,t,c:long_runs.report(n,d,k1,k2,p,ell,L,H,t,plan,c),rng)


if __name__=='__main__':
    cells()
    for n in (12,64):
        main(n)
