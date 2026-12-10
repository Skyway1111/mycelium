from argparse import ArgumentParser
from random import Random
from geometry import choose, physical_passes, shifts, w19
from reporter import native, solve


def physical(n,g,bits,chart,sign,seed,native_k=False):
    a,b=shifts(n)
    rng=Random(seed)
    N=1<<n
    # Exercise a real free top bit and both reporting passes even at widths
    # whose rounded optimal cut has no whole bit of saving.
    run=n-a-rng.randint(1,2)
    h=min(run,n-g-2*b if g else n)
    c=max(1,min(h,2))
    stride=(sign*(rng.randrange(1,1<<a) | (rng.randrange(1,1<<(n-a-run))<<(a+run))))%N
    k1,k2=(0xbf58476d1ce4e5b9,0x94d049bb133111eb) if native_k else (rng.getrandbits(n)|1,rng.getrandbits(n)|1)
    parts=physical_passes(n,k1,stride,g,run,c,sign)
    return native(n,g,bits,seed,chart,stride,k1,k2,parts)


def public():
    for n in (12,15):
        rng=Random(n)
        N=1<<n
        k1,k2=359,971
        for sign in (1,-1):
            G=sign*((1<<(n-1))|37)%N
            x=rng.randrange(N)
            left,right=w19.mix(x,n,k1,k2),w19.mix(x+G,n,k1,k2)
            rows=[]
            for i in range(n):
                l,r=1<<i,rng.randrange(N)
                rows.append((l,r,((l&left).bit_count()+(r&right).bit_count())%2))
            ref=[u for u in range(N) if all(((l&w19.mix(u,n,k1,k2)).bit_count()+
                 (r&w19.mix(u+G,n,k1,k2)).bit_count())%2==t for l,r,t in rows)]
            case=dict(n=n,K1=k1,K2=k2,G=G,rows=rows)
            assert solve(case)==solve(case,True)==ref
            passes=physical_passes(n,k1,G,1,n-1-shifts(n)[0],1,sign)
            forced=sorted({x for part in passes for x in w19.prefix(n,k1,k2,G,rows,1,part)})
            assert native(n,1,n,0,'file',G,k1,k2,passes,rows)==forced==ref
    print('8 public sorted answer lists matched the forward scan and both implementations')


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--public',action='store_true')
    args=cli.parse_args()
    if args.public:public()
    else:
        print('n,g,oracle_bits,chart,passes,postings,probes,lifts,solutions',flush=True)
        for n in ([12,15] if args.smoke else range(12,25)):
            for j in (0,1):
                g=min(j,n-2*shifts(n)[1]-1)
                chart=('regular','singular','overlap')[(n+j)%3]
                print(physical(n,g,n,chart,1-2*j,444*n+j),flush=True)
        if not args.smoke:
            for j,(g,bits,chart) in enumerate([(3,19,'regular'),(5,20,'singular'),(7,20,'overlap'),(0,19,'regular')]):
                print(physical(64,g,bits,chart,1-2*(j%2),21000+j,True),flush=True)
            for phase,chart in enumerate(('regular','overlap')):
                a,_=shifts(64); sign=1-2*phase
                d=sum(((i+phase)&1)<<i for i in range(a))
                stride=(sign*((3<<62)|d))%(1<<64)
                direction,g,run,c=choose(64,stride)
                assert (direction,run,c)==(sign,32,1)
                k1,k2=0xbf58476d1ce4e5b9,0x94d049bb133111eb
                parts=physical_passes(64,k1,stride,g,run,c,direction)
                print(native(64,g,19,21400+phase,chart,stride,k1,k2,parts),flush=True)
