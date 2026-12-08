"""Exercise both marginal passes, inherited relabelings and every periodic origin."""
from itertools import product
from random import Random
from math import lcm
import sys
import numpy as np
from verify import run,instance
from graph import canonical,digit,shear
from periodic_census import FAMILIES
from planner import shifts,offers
from reporting import prepare,native,model,w19,solve
from typed import UNIT
from proofs import PRICE
from folded_grid import plan


def supplied():
    n=15;a,_=shifts(n);L=7;mask=(1<<L)-1;s=t=16;G=instance(n,L,s,t,0,2207);rng=Random(22175);k1,k2=557,1031
    U,V,pot,rec=model('transport',L,s,t);val=offers()[L,s,t][0]
    def category(u):
        w=(u+G)% (1<<n);x=(u^(u>>a))&mask;y=(w^(w>>a))&mask
        tail=bool(np.any((pot[0][:,x]//UNIT+pot[1][:,y]//UNIT+2)*PRICE<val))
        return 'tail' if tail else 'asymmetric'
    witnesses={}
    for u in range(1<<n):
        witnesses.setdefault(category(u),u)
        if len(witnesses)==2:break
    assert len(witnesses)==2
    for kind,u in witnesses.items():
        x=w19.mix(u,n,k1,k2);y=w19.mix(u+G,n,k1,k2);rows=[]
        for i in range(n):
            l=1<<i;r=rng.getrandbits(n);rows.append((l,r,((l&x).bit_count()^(r&y).bit_count())&1))
        case=dict(n=n,K1=k1,K2=k2,G=G,rows=rows,blocks=[(0,L,'transport')],cut=0,formal=True)
        seedlist=[]
        for z in range(1<<n):
            x=w19.mix(z,n,k1,k2);y=w19.mix(z+G,n,k1,k2)
            if all((((l&x).bit_count()^(r&y).bit_count())&1)==v for l,r,v in rows):seedlist.append(z)
        assert u in seedlist and solve(case)==solve(case,True)==seedlist
        print(kind,n,u,seedlist)

if __name__=='__main__':
    if '--public' in sys.argv:supplied();exit()
    print('case,first,second,phase,n,g,oracle_bits,chart,passes,postings,probes,lifts,solutions',flush=True)
    def emit(k,a,b,h,res):print(k,a,b,h,res,sep=',',flush=True)
    i=0
    for A,B in FAMILIES:
        for phase in range(lcm(len(A),len(B))):
            for n in (12+i%13,64):
                a,b=shifts(n);rng=Random(220700+i+13*n);G=digit(A,a,phase)|(digit(B,n-a,phase)<<a)
                k1=(1+(rng.getrandbits(n-b)<<b)) if i%2 else rng.getrandbits(n)|1;k2=rng.getrandbits(n)|1
                if i%2:P=plan(n,k1);g=P[0][0]
                else:g=a//4;P=prepare(n,G,k1,[],g)
                bits=n if n<64 else 20;chart=('regular','singular','overlap','empty')[i%4]
                emit('period',A,B,phase,native(n,g,bits,22070+i,chart,G,k1,k2,P))
            i+=1
    assert i==79
    catalog=offers()
    for L in (13,14,15,16):
        key=next(k for k,v in catalog.items() if k[0]==L and v[2]=='legacy' and k[1:]!=(0,0))
        emit('inherited',key[1],key[2],0,run(64,*key,'legacy',15,22390+L))
    emit('formal-index',16,16,0,run(64,7,16,16,'transport',15,22392,g=2,formal=True))
