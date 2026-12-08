"""Native sorted-list oracle and a direct prefix cross-check for score filters."""
from random import Random
from argparse import ArgumentParser
from iid import prepare, shifts, w19, solve
from reporter import native
from catalogue import patterns


def stride(n,L,h,seed):
    # Both incompletely specified limbs may have arbitrary high digits.
    a,_=shifts(n); rng=Random(seed);N=1<<n
    G=rng.randrange(N)
    if L:
        mask=(1<<L)-1
        comp=[rng.randrange(2)*mask for _ in range(2)]
        change=rng.randrange(2)<<(L-2)
        for off,c in zip((h,h+a),comp):
            G=(G&~(mask<<off)) | ((c^change^(rng.randrange(2)<<(L-1)))<<off)
    return G


def finite(n,g,bits,L,h,chart,seed):
    a,_=shifts(n);rng=Random(seed)
    if L and h+L>n-a:raise ValueError('unavailable raw slice')
    k1,k2=(0xbf58476d1ce4e5b9,0x94d049bb133111eb) if n==64 else (rng.randrange(1<<n)|1,rng.randrange(1<<n)|1)
    G=stride(n,L,h,seed)
    plans=prepare(n,G,k1,[(h,L)] if L else [],g)
    return native(n,g,bits,seed,chart,G,k1,k2,[part for _,part in plans])


def public():
    for n,L in ((12,0),(14,7),(17,8),(18,10)):
        rng=Random(n);N=1<<n
        k1,k2=359,411;G=0 if L==10 else stride(n,L,0,108+n)
        u=rng.randrange(N);x=w19.mix(u,n,k1,k2);y=w19.mix(u+G,n,k1,k2)
        rows=[]
        for j in range(n):
            l,r=1<<j,rng.randrange(N)
            rows.append((l,r,((x&l).bit_count()^(y&r).bit_count())%2))
        ref=[]
        for u in range(N):
            x=w19.mix(u,n,k1,k2);y=w19.mix(u+G,n,k1,k2)
            if all(((x&l).bit_count()^(y&r).bit_count())%2==t for l,r,t in rows):ref.append(u)
        for explicit in (True,False):
            case=dict(n=n,K1=k1,K2=k2,G=G,rows=rows)
            if explicit:
                blocks=[(0,L,*patterns()[(L,0,0)][1])] if L==10 else [(0,L)] if L else []
                case.update(cut=0,blocks=blocks)
            assert solve(case)==solve(case,True)==ref
    print('8 public sorted answer lists matched the independent forward scan and both reporters')


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--public',action='store_true');args=p.parse_args()
    if args.public:public()
    else:
        print('n,g,oracle_bits,chart,passes,postings,probes,lifts,solutions',flush=True)
        for n in ([12,14,17] if args.smoke else range(12,25)):
            a,_=shifts(n);fits=[L for L in (7,8,9) if L<=n-a]
            L=fits[n%len(fits)] if fits else 0
            print(finite(n,0,n,L,0,('regular','singular','overlap')[n%3],21000+n),flush=True)
        if not args.smoke:
            for j,(g,bits,L,h,chart) in enumerate(((0,19,9,3,'regular'),(2,19,8,0,'singular'),
                    (3,20,7,0,'overlap'),(1,19,7,2,'regular'),(0,19,8,1,'empty'))):
                print(finite(64,g,bits,L,h,chart,21250+j),flush=True)

        if not args.smoke:
            k1,k2=0xbf58476d1ce4e5b9,0x94d049bb133111eb
            pp=prepare(64,0,k1,[(0,7),(8,7)],0)
            print(native(64,0,18,21375,'singular',0,k1,k2,[v for _,v in pp]),flush=True)
            G=2046
            pp=prepare(64,G,k1,[(0,12,'projected',2,0,61444),(14,7)],0)
            print(native(64,0,18,21376,'regular',G,k1,k2,[v for _,v in pp]),flush=True)
            # Change the actual index cut while retaining one common affine section.
            G=stride(64,7,0,21377)
            P=prepare(64,G,k1,[(0,7)],1);Q=prepare(64,G,k1,[(0,7)],3)
            assert len(P)==len(Q)==2
            print(native(64,1,19,21377,'overlap',G,k1,k2,[P[0],Q[1]]),flush=True)
            for n,bits,h,kind in ((22,22,0,'arc'),(64,19,1,'arc'),(64,18,0,'gray')):
                a,_=shifts(n);G=stride(n,10,h,21500+n)
                key=(10,(G>>h)&1023,(G>>(a+h))&1023)
                spec=patterns()[key][1] if kind=='arc' else ('gray',)
                assert spec[0]==kind
                blocks=[(h,10,*spec)]
                if kind=='gray':
                    G&=~((127<<14)|(127<<(a+14)));blocks.append((14,7))
                P=prepare(n,G,k1,blocks,0)
                print(native(n,0,bits,21500+n,'regular',G,k1,k2,[v for _,v in P]),flush=True)
