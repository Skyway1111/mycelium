"""Compare full sorted seed sets against forward scans and 64-bit affine-section scans."""
import argparse
from random import Random
from covers import factor, marker_counts, moments
from markers import rows
from solve import native,prepare,solve,shifts,mix,prefix


def grouped(spans,k=1,s=1):
    return dict(kind='markers',blocks=spans,threshold=k,picks=s)


def run(n,g,bits,seed,kind,G,factors,native_constants=False):
    r=Random(seed)
    k1,k2=(0xbf58476d1ce4e5b9,0x94d049bb133111eb) if native_constants else (
        r.getrandbits(n)|1,r.getrandbits(n)|1)
    return native(n,g,bits,seed,kind,G,k1,k2,prepare(n,k1,G,g,factors))


def public():
    rng=Random(1919)
    for n in [9,10,12,13]:
        a,_=shifts(n);N=1<<n
        k1,k2,G=(rng.getrandbits(n)|1 for _ in range(3))
        plant=rng.randrange(N);l=mix(plant,n,k1,k2);h=mix(plant+G,n,k1,k2)
        rows0=[[1<<j,rng.randrange(N)] for j in range(n)]
        obs=[[x,y,((x&l).bit_count()^(y&h).bit_count())&1] for x,y in rows0]
        spec=dict(n=n,K1=k1,K2=k2,G=G,rows=obs)
        oracle=[u for u in range(N) if all((((x&mix(u,n,k1,k2)).bit_count()^
                (y&mix(u+G,n,k1,k2)).bit_count())&1)==t for x,y,t in obs)]
        edge=rows(2,G%4,(G>>a)%4)
        # Deliberate false positives and overlap, including an unused label.
        rects=[([i],[j for j in range(4) if e>>j&1]) for i,e in enumerate(edge)]
        rects.extend([([0,1],[1,2]),([0],[1])])
        for f in (None,dict(kind='table',blocks=[[0,2]],rectangles=rects),grouped([[0,2],[2,2]]),
                  dict(kind='first',blocks=[[0,2],[2,2]],reverse=bool(n%2))):
            s=spec if f is None else {**spec,'cut':0,'factors':[f]}
            assert solve(s)==oracle==solve(s,True)
        try:solve({**spec,'cut':0,'factors':[dict(kind='table',blocks=[[0,2]],rectangles=[([0],[0])])]})
        except ValueError:pass
        else:raise AssertionError('invalid cover accepted')
    # All three passes may use separate cuts. Compare their union directly.
    n=13;N=1<<n;k1,k2,G=1691,3617,0x1555
    a,b=shifts(n);plant=3264;l=mix(plant,n,k1,k2);h=mix(plant+G,n,k1,k2)
    obs=[[1<<i,rng.randrange(N)] for i in range(n)]
    for row in obs:row.append(((row[0]&l).bit_count()^(row[1]&h).bit_count())&1)
    oracle=solve(dict(n=n,K1=k1,K2=k2,G=G,rows=obs))
    both=[set(),set()]
    for mode,cut in [('typical',1),('left-tail',0),('right-tail',1)]:
        f={**grouped([[0,1],[1,1]]),'mode':mode}
        assert not cut or n-cut-2*b>=2
        prep=prepare(n,k1,G,cut,[f])
        both[0].update(native(n,cut,n,0,'file',G,k1,k2,prep,obs))
        both[1].update(prefix(n,k1,k2,G,obs,cut,prep))
    assert sorted(both[0])==oracle==sorted(both[1])
    for twin in (False,True):
        for mode in ('all','typical','left-tail','right-tail'):
            f={**grouped([[0,2],[2,2],[4,2],[6,2]]),'mode':mode,'twins':twin}
            assert moments(factor(0,10,f)[1])==marker_counts(2,1,1,4,3,twin)[mode]
    from fractions import Fraction as Q
    first=dict(kind='first',blocks=[[0,2],[2,2]])
    f=(1-Q(2,4))**2;q=Q(3,4)
    assert moments(factor(0,9,first)[1])==(1,1+4*q,f+(1-f)*q)
    for L,d in ((3,2),(7,1)):
        n=16;N=1<<n;a,_=shifts(n);k1,k2=729,641
        G=(1<<(L-2))|(1<<(a+L-2))   # nontrivial shared shear
        spans=[[i*L,L] for i in range(d)]
        if d==2:G|=(1<<(2*L-2))|(1<<(a+2*L-2))
        rows0=[[1<<i,rng.randrange(N)] for i in range(n)]
        plant=rng.randrange(N);x=mix(plant,n,k1,k2);y=mix(plant+G,n,k1,k2)
        for row in rows0:row.append(((row[0]&x).bit_count()^(row[1]&y).bit_count())&1)
        spec=dict(n=n,K1=k1,K2=k2,G=G,rows=rows0,cut=0,factors=[
            dict(kind='midpoint',blocks=spans,threshold=5)])
        ref=[u for u in range(N) if all((((l&mix(u,n,k1,k2)).bit_count()^
              (h&mix(u+G,n,k1,k2)).bit_count())&1)==t for l,h,t in rows0)]
        assert solve(spec)==ref==solve(spec,True)
    print('18 public instances in both engines, separate-cut union in both engines, nine moment identities')


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--public',action='store_true')
    args=cli.parse_args()
    if args.public:
        public();raise SystemExit
    print('n,cut,oracle_bits,family,factors,left_posts,key_probes,lifts,solutions',flush=True)
    for n in ([12,16] if args.smoke else range(12,25)):
        a,b=shifts(n);u=Random(n*191).randrange(1<<n)
        alt=((1<<(n+(n%2)))-1)//3% (1<<n)
        if n%2:
            fs=[grouped([[0,2],[2,2]])];G=alt
        else:
            L=min(11,a)
            fs=[dict(kind='stars',blocks=[[0,L]],reverse=n%4==0)]
            # Mixing changing top digits into constant low columns exercises the star formula.
            m=(1<<(L-1))-1;G=u&~(m|(m<<a))
        print(run(n,0,n,1900+n,'regular' if n%2 else 'singular',G,fs),flush=True)
        g=max(1,a//4);ell=max(0,n-g-2*b)
        fs=[dict(kind='stars',blocks=[[0,min(3,ell)]],reverse=True)] if ell else []
        print(run(n,g,n,2300+n,'overlap' if n%3==0 else 'regular',u,fs),flush=True)
    if not args.smoke:
        for g,bits,kind,G,fs,prod in [
            (0,20,'regular',0x5555555555555555,[{**grouped([[0,8],[8,8]]),'twins':True}],False),
            (2,19,'singular',0x5555555555555555,[grouped([[0,2],[2,2],[4,2],[6,2]])],True),
            (4,20,'regular',0x9e3779b97f4a7c15,[grouped([[0,3],[3,3]])],True),
            (3,19,'overlap',0x63ed13188dc39945,[dict(kind='stars',blocks=[[0,3]]),
                                                    dict(kind='stars',blocks=[[3,4]],reverse=True)],False),
            (3,20,'regular',(1<<5)|(1<<35),[dict(kind='midpoint',blocks=[[0,7]],threshold=5)],False),
            (0,20,'singular',0,[dict(kind='stars',blocks=[[0,11]]),
                                dict(kind='stars',blocks=[[11,11]],reverse=True)],False)]:
            print(run(64,g,bits,1964+g,kind,G,fs,prod),flush=True)
        print(run(14,0,14,1999,'empty',0,[grouped([[0,3],[3,3]])]),flush=True)
