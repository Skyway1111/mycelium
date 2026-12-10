"""Sorted-list oracle on full words, native affine sections and each supplied certificate."""
from argparse import ArgumentParser
from pathlib import Path
from random import Random
import csv
from graph import canonical
from planner import HERE,shifts,offers,orbit
from reporting import prepare,native,solve,w19
from high_window import factor


def instance(n,L,s,t,h,seed):
    rng=Random(seed);a,_=shifts(n);m=(1<<L)-1
    G=rng.getrandbits(n)
    for j,val in ((h,s),(a+h,t)):G=(G&~(m<<j))|(val<<j)
    return G% (1<<n)


def run(n,L,s,t,kind,bits,seed,h=0,g=0,formal=False):
    a,_=shifts(n);rng=Random(seed);K1,K2=(0xbf58476d1ce4e5b9,0x94d049bb133111eb) if n==64 else (rng.getrandbits(n)|1,rng.getrandbits(n)|1)
    members=orbit(L,s,t) if L else [(0,0)]
    overlap=(1<<max(0,L-a))-1
    s0,t0=rng.choice([(v,w) for v,w in members if ((v>>a)^w)&overlap==0])
    G=instance(n,L,s0,t0,h,seed)
    if L:
        m=(1<<L)-1; actual=(G>>h&m,G>>(a+h)&m)
        assert actual==(s0,t0) and canonical(L,*actual)[:2]==(s,t)
    spans=[(h,L,kind)] if L else [];plans=prepare(n,G,K1,spans,g,formal)
    chart=('regular','singular','overlap','empty')[seed%4];return native(n,g,bits,seed,chart,G,K1,K2,plans)


def high(n,bits,seed):
    a,_=shifts(n);rng=Random(seed);height=n-2*a
    if not height:return None
    c=min(3,height);h=0;j=a-int(n>20);K1=1+((rng.getrandbits(n-j)|1)<<j);K2=rng.getrandbits(n)|1;G=rng.getrandbits(n)
    if seed%2:G&=~((1<<(c+1))-1)
    else:G&=~(((1<<(c+1))-1)<<a)
    g=3 if n==64 else 0;plans=factor(n,K1,G,g,h,c,j)
    return native(n,g,bits,seed,('regular','singular','overlap')[seed%3],G,K1,K2,plans)


def public():
    E=offers();keys=[(k,v[2]) for k,v in E.items() if v[2] in ('score','transport')];expected=0
    for n,spec in ((12,None),(15,next((a for a in keys if a[0][0]==7),None)),(17,next((a for a in keys if a[0][0]==8),None)),(17,((9,0,0),'literal')),(15,'high')):
        rng=Random(n+expected);N=1<<n;a,_=shifts(n);g=0;k1,k2=rng.randrange(N)|1,rng.randrange(N)|1;case={}
        if spec=='high':G=rng.randrange(N)&~3;j=a;k1=1+(7<<j);case={'cut':0,'high_window':{'h':0,'c':1,'j':j}}
        elif spec:
            (L,s,t),kind=spec;G=instance(n,L,s,t,0,n);case={'cut':g,'blocks':[(0,L,kind)]}
        else:G=rng.randrange(N)
        z=rng.randrange(N);x=w19.mix(z,n,k1,k2);y=w19.mix(z+G,n,k1,k2);rows=[]
        for j in range(n):
            l=1<<j;r=rng.randrange(N);rows.append((l,r,((l&x).bit_count()^(r&y).bit_count())%2))
        oracle=[]
        for u in range(N):
            x=w19.mix(u,n,k1,k2);y=w19.mix(u+G,n,k1,k2)
            if all(((l&x).bit_count()^(r&y).bit_count())%2==v for l,r,v in rows):oracle.append(u)
        case.update(n=n,K1=k1,K2=k2,G=G,rows=rows)
        assert solve(case)==solve(case,True)==oracle;expected+=2
    print(expected,'public sorted lists, including both implementations')


def main():
    p=ArgumentParser();p.add_argument('--all-models',action='store_true');p.add_argument('--shard',type=int,nargs=2,default=(0,1));p.add_argument('--smoke',action='store_true');p.add_argument('--public',action='store_true');o=p.parse_args()
    if o.public:public();return
    print('model,L,s,t,n,g,oracle_bits,chart,passes,postings,probes,lifts,solutions',flush=True)
    def emit(kind,k,line):print(kind,*k,line,sep=',',flush=True)
    if o.all_models:
        files=sorted((HERE/'scores').glob('*.npz'))
        for i,path in enumerate(files):
            if i%o.shard[1]!=o.shard[0]:continue
            kind,L,s,t=path.stem.split('-');key=tuple(map(int,(L,s,t)));L,s,t=key
            # Each individual trained dictionary, both raw-lane orderings over the suite.
            n=max(15,2*L);seed=223000+i;emit(kind,key,run(n,L,s,t,kind,n,seed));h=i%3;g=max(0,min(2,10-h-L));emit(kind,key,run(64,L,s,t,kind,12,seed+501,h=h,g=g))
            from reporting import model,score_group
            score_group.cache_clear();model.cache_clear()
        return
    E=offers();models=[(k,p[2]) for k,p in E.items() if p[2] in ('score','typed','transport') and k[1:]!=(0,0)]
    for n in ([12,15,18] if o.smoke else range(12,25)):
        a,_=shifts(n);eligible=[v for v in models if v[0][0]<=min(a,n-a)];key,kind=eligible[n%len(eligible)] if eligible else ((0,0,0),'base');emit(kind,key,run(n,*key,kind,n,22000+n))
        if n-2*a:emit('higher',(0,0,0),high(n,n,22401+n))
        if n>=17 and not o.smoke:emit('literal',(9,0,0),run(n,9,0,0,'literal',n,22600+n))
    if o.smoke:return
    for i,((L,s,t),kind) in enumerate([models[i*len(models)//4] for i in range(4)]+[((9,0,0),'literal')]):emit(kind,(L,s,t),run(64,L,s,t,kind,19+i%2,22450+i,h=i%3))
    for i in range(2):emit('higher',(0,0,0),high(64,20,22481+i))
    for k,kind in models:
        if kind=='transport':
            L,s,t=k;emit('type-bins',k,run(64,L,s,t,kind,16,22910,formal=True));break
    # Two distinct windows, including a fractional and a nonconstant score factor.
    key,kind=next(z for z in models if z[0][0]==8);L,s,t=key;a,_=shifts(64);G=instance(64,L,s,t,12,22990);G&=~(511|(511<<a));k1,k2=117,333
    P=prepare(64,G,k1,[(0,9,'literal'),(12,L,kind)],0);emit('product',key,native(64,0,18,22990,'singular',G,k1,k2,P))

if __name__=='__main__':main()
