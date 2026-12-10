"""Independent block counts and exact circular-interval unions at small physical widths."""
from collections import Counter, defaultdict
from functools import lru_cache
from fractions import Fraction
import subprocess
import sys
from itertools import product
import json
from random import Random
from investigate import ROOT,K2,unshift


def block(r,types):
    M=1<<r; total=0
    profiles=range(M if types==4 else 1)
    for a,b,d,e in product(range(M),profiles,range(M),profiles):
        points={((u+v)%M,((u&a)+(v&d))%M,((u&b)+(v&e))%M) for u,v in product(range(M),repeat=2)}
        total+=len(points)
    return total



def means(types,lengths):
    steps={}
    for a,b in product(range(types),repeat=2):
        v,w=1+2*a,1+2*b  # each direction stores the three binary coordinates
        for carry in range(8):
            row=[0]*8
            for l,h in product((0,1),repeat=2):
                x=v*l; y=w*h
                output=x^y^carry; new=(x&y)|(x&carry)|(y&carry)
                row[output]|=1<<new
            steps[a,b,carry]=row
    @lru_cache(None)
    def next_counts(mask):
        counts=Counter()
        for a,b in product(range(types),repeat=2):
            ends=[0]*8
            for carry in range(8):
                if mask&(1<<carry):
                    for i,v in enumerate(steps[a,b,carry]): ends[i]|=v
            counts.update(x for x in ends if x)
        return counts
    groups=({1,2},{3,9}) if types==2 else ({1,2,8,32,128},{3,9,33,129})
    matrix=((10,2),(6,8)) if types==2 else ((52,4),(66,20))
    for j,group in enumerate(groups):
        for state in group:
            ctr=next_counts(state)
            assert set(ctr)<=groups[0]|groups[1]
            assert tuple(sum(ctr[s] for s in g) for g in groups)==matrix[j]
    counts={1:1}
    for i in range(1,max(lengths)+1):
        nxt=Counter()
        for start,count in counts.items():
            for end,mult in next_counts(start).items(): nxt[end]+=count*mult
        counts=nxt
        if i in lengths:
            numerator=sum(counts.values())
            if i<=3: assert numerator==block(i,types)
            yield dict(r=i,types=types,numerator=numerator,denominator=types**(2*i),states=len(counts))

def length(residues,I,W,P):
    pts=sorted(I*x%P for x in residues); L=2*W+1
    return sum(min(L,(v-u)%P or P) for u,v in zip(pts,[*pts[1:],pts[0]]))


def audit(n):
    k=(15*n+32)//64; a,b=(30*n+32)//64,(27*n+32)//64; h=min(k,n-2*b); c=k-h
    N,P=1<<k,1<<n; m=P//N; s1=n-k-b; s2=max(0,n-k-2*b); W=2*((1<<(n-a))-1)
    # Disjoint signed differences are recoverable when < half of the band spacing.
    assert 2*(N-1)<(1<<b) and 2*((1<<h)-1)<(1<<(s1-s2))
    rng=Random(30111+n); rawsum=0; prob=0
    for idx in range(4):
        lows=[rng.randrange(m) for _ in range(2)]
        digits=[unshift(v,b) for v in lows]; masks=[((v>>s1)&(N-1),(v>>s2)&((1<<h)-1)) for v in digits]
        actual=defaultdict(set)
        for l,r in product(range(N),repeat=2):
            yl=unshift(lows[0]+m*l,b); yh=unshift(lows[1]+m*r,b)
            (a1,b1),(a2,b2)=masks
            virtual=(r-l,(r^a2)-(l^a1),(r^(b2<<c))-(l^(b1<<c)))
            actual[(yh-yl)%P].add(virtual)
        maxmult=max(map(len,actual.values())); assert maxmult<=4
        total=1<<(k+((a1^a2)|((b1^b2)<<c)).bit_count()); assert len(actual)*4>=total
        rawsum+=len(actual)
        units=range(1,P,2) if n==12 else [rng.randrange(1,P,2) for _ in range(32)]
        coverage=sum(length(actual,I,W,P) for I in units); den=P*len(units); prob+=coverage/den
        if n==12:
            v=len(actual)*(2*W+1); assert coverage*(P+4*v)>=den*v
    print(json.dumps(dict(n=n,k=k,mean_raw_support=rawsum/4,mean_covered_G=prob/4,anchors=4,units_per_pair=len(units))))

def native():
    P,N=1<<64,1<<15; W=2*((1<<34)-1); L=2*W+1
    low=next(means(2,[5])); high=next(means(4,[10]))
    support=Fraction(low['numerator']*high['numerator'],4*low['denominator']*high['denominator'])
    lower=support*L/(1+4*Fraction(N*N*L,P)); assert lower**2>1<<113
    print(json.dumps(dict(test='exact mean bound',n=64,k=15,lower_numerator=lower.numerator,lower_denominator=lower.denominator)),flush=True)
    rng=Random(622041); J=pow(K2,-1,P)
    for trial in range(8):
        I=rng.getrandbits(64)|1; G=rng.getrandbits(64); raw=[64,15,I,J,G]
        for side in range(2):
            axes=[(rng.getrandbits(34)<<15)|(1<<i) for i in range(15)]; base=rng.getrandbits(49)
            rows=[]
            for index in rng.sample(range(N),16):
                x=base
                for i,vec in enumerate(axes):
                    if index>>i&1: x^=vec
                rows.append(x)
            raw.extend([len(rows),*rows])
        hits=subprocess.run([ROOT/'.tiles','oracle'],input=' '.join(map(str,raw)).encode(),capture_output=True,check=True).stdout
        assert len(hits)==256
        print(json.dumps(dict(test='sparse full-word sweep',n=64,k=15,trial=trial,I=I,G=G,pairs=len(hits),positive=sum(hits))),flush=True)

if __name__=='__main__':
    if sys.argv[1:]==['native']: native()
    elif sys.argv[1:]==['blocks']:
        for types in (2,4):
            for row in means(types,[1,2,3,4,5,6,16,64,256,512]): print(json.dumps(row,separators=(',',':')))
    else:
        for n in range(12,25): audit(n)
