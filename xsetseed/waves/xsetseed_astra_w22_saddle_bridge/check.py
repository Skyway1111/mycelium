import argparse
from random import Random
from shared import Elim, band, domain, forward, inverse_mixer, lin, matrix, mix, oracle, saddle_dimension, shifts, table, U64, vinv, vmul
import correlated


def rank(v):
    return len(Elim(v).order)


def dense(n,rng):
    # In odd dimensions extend the even chart with one middle coordinate.
    # Its own paired projections are checked directly; the half-quadrant theorem is even-dimensional.
    g=max(1,(23*n+64)//128)
    h=0
    m=n - n%2
    w=m//2
    g=min(g,(w-(3 if w%2 else 0))//2)
    base=correlated.family(m,g,rng)
    if n%2:
        at=m//2
        def insert(x):
            return (x% (1<<at)) | ((x>>at)<<(at+1))
        R=[insert(x) for x in base]
        R.insert(at,1<<at)
    else:
        R=base
        w=n//2
        assert all(rank([(x>>i)% (1<<w) for x in R[j:j+w]])==w for i in (0,w) for j in (0,w))
        for i in range(n):
            ids=[(i+k)%n for k in range(w)]
            assert rank([1<<j for j in ids]+[R[j] for j in ids])==n
    E=Elim(R)
    ri=[E.reduce(1<<i)[1] for i in range(n)]
    assert not E.kernel
    assert all([v>>(n-g) for v in cols[-g:]]==[1<<i for i in range(g)] for cols in (R,ri))
    L=matrix(n,rng,'same')[0]
    H=[lin(L,x) for x in R]
    k1,k2,G = rng.getrandbits(n)|1,rng.getrandbits(n)|1,rng.getrandbits(n)
    if n==64:
        k1,k2,G=0xbf58476d1ce4e5b9,0x94d049bb133111eb,0x9e3779b97f4a7c15
    for tag in (['physical','uniform','zero-stride'] if n in (12,64) else ['physical']):
        if tag=='zero-stride':
            G=0
        xs=rng.getrandbits(n)
        u=inverse_mixer(n,k1,k2)(xs)
        target=lin(L,xs)^lin(H,mix(u+G,n,k1,k2)) if tag!='uniform' else rng.getrandbits(n)
        section=None
        if n==64:
            free=band(n-g,n)|band(11,18)
            fixed=((1<<n)-1)^free
            section=fixed,xs&fixed
            lt,rt=table(L),table(H)
            ref=[]
            for xx in domain(section[1],free):
                seeds=vinv(xx,n,k1,k2)
                yy,_=forward(seeds+U64(G),n,k1,k2)
                ref.extend(map(int,seeds[(vmul(xx,lt)^vmul(yy,rt))==U64(target)]))
            ref.sort()
            size=1<<free.bit_count()
        else:
            size=1<<n
            ref=oracle(n,k1,k2,G,L,H,target,0,size-1)
        cnt=[0,0,0]
        got=sorted(correlated.report(n,k1,k2,G,L,H,target,g,h,cnt,section))
        assert got==ref,(n,tag,cnt,got[:10],ref[:10])
        print(n,'correlated-'+tag,size,len(got),*cnt,sep=',',flush=True)


if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('suite')
    arg.add_argument('widths',type=int,nargs='*')
    args=arg.parse_args()
    for n in args.widths or [*range(12,25),64]:
        rng=Random(0x22C00+n)
        if args.suite=='dense':
            dense(n,rng)
        else:
            from saddle_check import check
            check(n,args.suite,rng)
