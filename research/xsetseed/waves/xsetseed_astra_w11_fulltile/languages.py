"""Literal right residual languages on all balanced column cuts through native k=11."""
import json
from random import Random
from audit import chart, fields


def raw_words(side,k,c):
    N=1<<k; H=N>>c
    tails={}
    words=[]
    for q,x,y,a,b,_ in side:
        tail=tails.setdefault((x//N,y//H),len(tails))
        fields=(q%N,x%N,(y%H)<<c,a,b<<c,tail)
        words.append(sum(z<<(k*i) for i,z in enumerate(fields)))
    return words


def measure(k,family):
    n=64
    I,J,G,sides=chart(n,k,family,False)
    labels,_,_,_=fields(n,k,I,J,G,sides)
    c=max(0,k-10); N=1<<k; d=2*k-c
    l,r=(raw_words(s,k,c) for s in labels)
    def profile(bits):
        selected=sum(bits<<(j*k) for j in range(5))
        groups={}
        for w in r:
            groups.setdefault(w&selected,set()).add(w&~selected)
        residuals=len({frozenset(group) for group in groups.values()})
        suffixes=len({w&~selected for w in l})
        return residuals,suffixes,residuals*suffixes
    balanced=[bits for bits in range(N) if abs(2*(bits.bit_count()+(bits>>c).bit_count())-d)<=2]
    if k==15:
        balanced=Random(44102).sample(balanced,32)
    least=min((profile(bits)[2],bits) for bits in balanced)
    print(json.dumps(dict(k=k,family=family,balanced_tested=len(balanced),least_entries=least[0],
                          attaining_columns=least[1],least_profile=profile(least[1]),
                          natural={str(j):profile((1<<j)-1) for j in {1,k//2,k-1}})),flush=True)


if __name__=="__main__":
    for family in ("production","denominator"):
        for k in (9,10,11,15):
            measure(k,family)
