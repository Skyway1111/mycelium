"""Compare the two-ray reporter against a full forward or independent inverse slice oracle."""
from argparse import ArgumentParser
from random import Random
from planner import shifts
from folded_grid import parameters,plan
from reporting import native,solve,w19


def case(n, i, public=False):
    rng=Random(224400+103*n+i); a,b=shifts(n); mod=1<<n; B=1<<b
    q,d=((1,1),(3,-1),(-3,5),(5,3))[i%4]
    k1=(q*pow(d,-1,B))%B | (rng.getrandbits(n-b)<<b); k2=rng.getrandbits(n)|1
    g,r,_=parameters(n,k1,q); assert r==((d+B//2)%B)-B//2
    G=rng.getrandbits(n)
    if i%2==0:
        k=min(a,n-a,7);mask=(1<<k)-1; s=sum((j&1)<<(j) for j in range(k))
        G=(G&~(mask|(mask<<a))) | ((s<<a) if i%4==0 else s)
    P=plan(n,k1,q);chart=('regular','singular','overlap','empty')[i%4]
    if public:
        u=rng.randrange(mod);x=w19.mix(u,n,k1,k2);y=w19.mix(u+G,n,k1,k2);rows=[]
        for k in range(n):
            l=1<<k;r=rng.randrange(mod);rows.append((l,r,((x&l).bit_count()^(y&r).bit_count())&1))
        spec=dict(n=n,G=G,K1=k1,K2=k2,rows=rows,dilation=q);oracle=[]
        for u in range(mod):
            x=w19.mix(u,n,k1,k2);y=w19.mix(u+G,n,k1,k2)
            if all((((x&l).bit_count()^(y&r).bit_count())&1)==t for l,r,t in rows):oracle.append(u)
        assert solve(spec)==solve(spec,True)==oracle
        del spec['dilation'];assert solve(spec)==solve(spec,True)==oracle
        return len(oracle)
    return native(n,g,n if n<64 else 21,224400+n+i,chart,G,k1,k2,P)

if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--public',action='store_true');o=p.parse_args()
    if o.public:
        print([case(12+i,i,True) for i in range(4)]);quit()
    print('n,g,oracle_bits,chart,passes,postings,probes,lifts,solutions',flush=True)
    for n in ((12,15,64) if o.smoke else (*range(12,25),64)):
        for i in (range(1) if o.smoke else range(4) if n==64 else (0,1+n%3)):
            print(case(n,i),flush=True)
