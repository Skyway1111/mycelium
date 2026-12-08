"""Exact counterexamples for correlated centre chains on the specified finite blocks."""
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
from math import lcm
import csv
from structural import HERE
from block_laws import FAMILIES,digit

def evaluate(L,m,x,y,weights,stick,step,code):
    q=1<<m;den=4*q
    # Uniform initial state. Subsequent centre either advances by 'step' or redraws uniformly.
    law=[1]*q;d0=q;norm=1;blocks=0
    mask=q-1
    for pos in range(0,L,m):
        width=min(m,L-pos);b=1<<width
        if blocks:
            sm=sum(law);law=[stick*q*law[(j-step)%q]+(4-stick)*sm for j in range(q)];d0*=den
        u=(x>>pos)&(b-1);v=(y>>pos)&(b-1)
        if code==1:u^=u>>1;v^=v>>1
        if code==2:v^=b-1
        # The p=8/5 moment of w(distance)^5 is the average of w(distance)^8.
        sums=sum(weights[j.bit_count()]**8 for j in range(b))
        for j in range(q):
            d=(j&(b-1))^u;e=(j&(b-1))^v
            law[j]*=(weights[d.bit_count()]*weights[e.bit_count()])**5
        norm*=sums;blocks+=1
    # Raise normalized affinity to the fourth power: total exponent per two shores is 5.
    return (sum(law)**4)*(1<<L)**5, d0**4*norm**5

def run():
    rng=Random(230372); rows=[]
    for s,t in FAMILIES:
        for h in range(lcm(len(s),len(t))):
            for L in range(10,15):
                a,b=digit(s,h,L),digit(t,h,L);mask=(1<<L)-1
                witnesses=[(rng.randrange(mask+1),rng.randrange(mask+1),rng.randrange(2),rng.randrange(2)) for _ in range(90)]
                for m in (2,3):
                    choices=[(4,3,1,1),(5,2,2,1),(5,4,2,1),(3,1,1,1)]
                    for wi,w in enumerate(choices):
                        for stick,step,code in product((1,2,3,4),(0,1),(0,1,2)):
                            for X,Y,i,j in witnesses:
                                x=X^Y;y=((X+a+i)^(Y+b+j))&mask
                                left,right=evaluate(L,m,x,y,w,stick,step,code)
                                if left<=right:break
                            else:raise RuntimeError(('unresolved chain',s,t,h,L,m,wi,stick,step,code))
                            rows.append((s,t,h,L,m,wi,stick,step,code,X,Y,i,j))
    dest=HERE/'markov.csv'
    with dest.open('w') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow('s t phase width block dictionary persistence step recoding X Y carryX carryY'.split());w.writerows(rows)
    print('chains',len(rows),'certificate sha256',sha256(dest.read_bytes()).hexdigest())

if __name__=='__main__':run()
