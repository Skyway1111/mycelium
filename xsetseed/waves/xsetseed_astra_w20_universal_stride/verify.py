"""Compare the pass union to independent full-width and affine-section oracles."""
import argparse
from random import Random
from physical import native,plans,prepare,shifts,solve,w19


def run(n,G,g,c,bits,kind,seed,production=False):
    rng=Random(seed);N=1<<n;k1,k2=(0xbf58476d1ce4e5b9,0x94d049bb133111eb) if production else (rng.getrandbits(n)|1,rng.getrandbits(n)|1)
    g,h,c=plans(n,G,(g,c));return native(n,g,bits,seed,kind,G%N,k1,k2,prepare(n,G,k1,g,h,c))


def public():
    rng=Random(2001)
    for n in (10,12,13):
        N=1<<n;a,_=shifts(n);k1,k2=(rng.randrange(N)|1 for _ in range(2))
        for h in (0,1):
            d=rng.randrange(1<<(a-1+h),1<<(a+h));G=(-d if h else d)%N
            u=rng.randrange(N);x=w19.mix(u,n,k1,k2);y=w19.mix(u+G,n,k1,k2)
            rows=[[1<<j,rng.randrange(N)] for j in range(n)]
            for row in rows:row.append(((row[0]&x).bit_count()^(row[1]&y).bit_count())&1)
            spec=dict(n=n,K1=k1,K2=k2,G=G,rows=rows,physical_cut=[0,3]);expected=[]
            for v in range(N):
                l=w19.mix(v,n,k1,k2);r=w19.mix(v+G,n,k1,k2)
                if all((((a&l).bit_count()^(b&r).bit_count())&1)==t for a,b,t in rows):expected.append(v)
            assert expected==solve(spec)==solve(spec,True)==solve({k:v for k,v in spec.items() if k!='physical_cut'})
    print('six public planted matrices, both implementations and automatic selection')


def main():
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--public',action='store_true');args=p.parse_args()
    if args.public:return public()
    print('n,g,oracle_bits,chart,passes,postings,probes,lifts,solutions',flush=True)
    for n in ([12,15] if args.smoke else range(12,25)):
        a,b=shifts(n);N=1<<n;alt=sum(1<<i for i in range(0,a,2));ell=n-1-2*b
        print(run(n,alt if n%2 else -alt,1 if ell>=1 else 0,2 if ell>=2 else 1,n,'regular' if n%2 else 'singular',20200+n),flush=True)
        d=(1<<a)|Random(n).randrange(1<<a);print(run(n,-d if n%2 else d,0,min(4,a-1),n,'overlap' if n%3 else 'regular',20300+n),flush=True)
        # A full alternating upper limb over an exactly zero lower limb is the unresolved orientation.
        G=(sum(1<<j for j in range(0,n-a,2))<<a)%N;k1,k2=Random(n+11).getrandbits(n)|1,Random(n+12).getrandbits(n)|1
        gg,hh,cc=plans(n,G);print(native(n,gg,n,20400+n,'regular',G,k1,k2,prepare(n,G,k1,gg,hh,cc)),flush=True)
    if not args.smoke:
        print(run(14,0,0,2,14,'empty',20100),flush=True)
        for g,h,c,kind,neg in [(8,0,2,'regular',0),(5,1,4,'singular',1),(4,2,4,'overlap',0),(0,3,8,'regular',1)]:
            a=30;d=(1<<(a+h-1))|sum(1<<j for j in range(0,a+h-1,2));print(run(64,-d if neg else d,g,c,20,kind,20650+g,not neg),flush=True)
        for phase in (0,1):
            G=sum(1<<j for j in range(30+phase,64,2));k1,k2=0xbf58476d1ce4e5b9,0x94d049bb133111eb;gg,hh,cc=plans(64,G)
            print(native(64,gg,20,20901+phase,'regular',G,k1,k2,prepare(64,G,k1,gg,hh,cc)),flush=True)

if __name__=='__main__':main()
