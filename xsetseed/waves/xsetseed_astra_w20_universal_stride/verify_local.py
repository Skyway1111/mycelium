"""Full output-fiber checks for the catalog, midpoint and normalized iid passes."""
import argparse
from random import Random
from physical import native,w19
from local import *


def check(n,g,bits,G,kind,fs,seed,k1=None,k2=None):
    rng=Random(seed);N=1<<n;a,_=shifts(n);k1=k1 or rng.getrandbits(n)|1;k2=k2 or rng.getrandbits(n)|1
    v,axes=grid(n,g,k1);pr=(v,axes,[normalized_factor(G,a,item) for item in fs]);return native(n,g,bits,seed,kind,G,k1,k2,[pr])


def public():
    rng=Random(2020)
    for n in (12,15):
        N=1<<n;a,_=shifts(n);k1,k2=3457,9753;G=(3<<a)|2;plant=rng.randrange(N);x=w19.mix(plant,n,k1,k2);y=w19.mix(plant+G,n,k1,k2)
        rows=[[1<<j,rng.randrange(N)] for j in range(n)]
        for row in rows:row.append(((row[0]&x).bit_count()^(row[1]&y).bit_count())&1)
        ref=[]
        for u in range(N):
            x=w19.mix(u,n,k1,k2);y=w19.mix(u+G,n,k1,k2)
            if all((((l&x).bit_count()^(r&y).bit_count())&1)==t for l,r,t in rows):ref.append(u)
        for spec in [None,dict(kind='seam',blocks=[[0,5]],k=2,good=0),dict(kind='projected',blocks=[[0,5]],k=2,reverse=True),dict(kind='signed',blocks=[[0,3],[3,2]],radius=2)]:
            instance=dict(n=n,K1=k1,K2=k2,G=G,rows=rows)
            if spec:instance.update(cut=0,factors=[spec])
            assert solve(instance)==ref==solve(instance,True)
        hybrid=dict(n=n,K1=k1,K2=k2,G=0,rows=rows,cut=0,factors=[dict(kind='markers',blocks=[[0,1],[1,1]],threshold=1,picks=1),dict(kind='midpoint',blocks=[[2,3]],threshold=4)])
        oracle=[u for u in range(N) if all((((l&w19.mix(u,n,k1,k2)).bit_count()^(r&w19.mix(u,n,k1,k2)).bit_count())&1)==t for l,r,t in rows)]
        assert solve(hybrid)==oracle==solve(hybrid,True)
    print('ten public cases in both implementations, including two marker/midpoint products')


def main():
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--public',action='store_true');args=p.parse_args()
    if args.public:return public()
    print('n,g,oracle_bits,chart,passes,postings,probes,lifts,solutions',flush=True)
    for n in ([12,15] if args.smoke else range(12,25)):
        a,b=shifts(n);N=1<<n;L=min(10,a);rng=Random(200*n);G=rng.randrange(N)&~(((1<<L)-1)*(1+(1<<a)))
        k=L//2;sh=1<<(L-2);G|=sh|(sh<<a)
        f=dict(kind='seam',blocks=[[0,L]],k=k,good=0,normalized=True,reverse=bool(n%2));print(check(n,0,n,G,'regular' if n%2 else 'singular',[f],1500+n),flush=True)
        g=1 if n-1-2*b>=1 else 0;ell=n-g-2*b if g else a;W=max(1,min(4,ell));s=Random(n+25).randrange(N)
        f=dict(kind='projected',blocks=[[0,W]],k=min(1,W-1),reverse=bool(n%2))
        print(check(n,g,n,s,'overlap' if n%3==0 else 'regular',[f],2500+n),flush=True)
        # Both refined cap kernels run on a full output cut, including multiple Hamming blocks.
        L=min(a,7);mask=(1<<L)-1;G=rng.randrange(N)&~(mask|(mask<<a))
        f=dict(kind='midpoint',blocks=[[0,L]],threshold=5) if n%2 else dict(kind='signed',blocks=[[0,3],[3,L-3]],radius=2)
        print(check(n,0,n,G,'regular',[f],3500+n),flush=True)
    if not args.smoke:
        k1,k2=0xbf58476d1ce4e5b9,0x94d049bb133111eb
        for g,bits,kind,G,f in [(0,19,'regular',(1<<8)|(1<<38),dict(kind='seam',blocks=[[0,10]],k=5,good=0,normalized=True)),
             (3,20,'singular',0x9e3779b97f4a7c15,dict(kind='projected',blocks=[[0,7]],k=1)),(3,19,'overlap',0,dict(kind='midpoint',blocks=[[0,7]],threshold=8)),
             (0,20,'regular',0x552005b25a005501,dict(kind='signed',blocks=[[0,4],[4,4]],radius=3)),(4,19,'regular',0,dict(kind='seam',blocks=[[0,6]],k=3,good=0))]:
            print(check(64,g,bits,G,kind,[f],20600+g,k1,k2),flush=True)

if __name__=='__main__':main()
