"""Cayley Hamming-ball midpoint for signed-digit stride blocks."""
from fractions import Fraction as Q
from functools import cache
from math import comb
from itertools import combinations
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'xsetseed_astra_w19_rectjoin'))
from bounds import logq

def center(g,L):
    mod=1<<L;d=(g+(g&1))%mod;half=mod//2
    def encode(y):
        value=y;transform=steps=0
        while value:
            j=(abs(value)&-abs(value)).bit_length()-1
            digit=value>>j
            sign=1 if digit%4==1 else -1
            value-=sign<<j
            if j>=L:continue
            if j==L-1:transform^=(1<<j)|(1<<(j-1))
            else:transform^=1<<(j-1);steps+=1
        return steps,transform
    # Pick a shortest low signed expansion and restore its possible top-bit offset.
    options=[]
    for v in (d%half,(d%half)-half):
        steps,tr=encode(v)
        if ((d-v)//half)&1:tr^=(1<<(L-1))|(1<<(L-2))
        options.append((steps,tr))
    return min(options)


def gray(x):return x^(x>>1)

def entropy(q):
    if q in (0,1):return Q(0),Q(0)
    l,h=logq(q);a,b=logq(1-q);return -q*h-(1-q)*b,-q*l-(1-q)*a

@cache
def radius(L,r):
    # Exact binary Hamming-ball cap rate per bit. Search rational radii approaching 1/2.
    delta=Q(r,L)
    if 5*r>=L:raise ValueError('no positive Hamming radius certificate')
    best=None
    for j in range(1,64):
        R=Q(1,2)-Q(j,128)
        if R<=delta/2:continue
        u=1-entropy(R)[1];h=(1-delta)*(1-entropy((R-delta/2)/(1-delta))[0]);saving=5*u/4-h
        if best is None or saving>best[0]:best=saving,R
    if best and best[0]>0:return best
    for j in range(7,64):
        R=Q(1,2)-Q(1,1<<j);u=1-entropy(R)[1];h=(1-delta)*(1-entropy((R-delta/2)/(1-delta))[0]);saving=5*u/4-h
        if saving>0:return saving,R
    raise ArithmeticError('radius not isolated')

@cache
def ball_tables(U,D,R):
    n=1<<U
    if 2*R<D:R=(D+1)//2
    ball=[sum(1<<j for j in S) for k in range(R+1) for S in combinations(range(U),k)]
    # At bounded widths a complete list of centers avoids the greedy setup.
    if U<=18:chosen=range(0,n,1<<max(0,R-(D+1)//2))
    else:
        errors=[sum(1<<j for j in S) for k in range(D+1) for S in combinations(range(U),k)]
        # Cover pairs (x,x^e). Each candidate touches at most |ball|^2 pairs.
        pending={(x,x^e) for x in range(n) for e in errors};chosen=[];options=set(range(n));allowed=set(ball)
        while pending:
            def hits(z):return sum((x^z) in allowed and (y^z) in allowed for x,y in pending)
            z=max(options,key=hits);chosen.append(z);options.remove(z)
            pending={(x,y) for x,y in pending if (x^z) not in allowed or (y^z) not in allowed}
    keys=[[] for _ in range(n)]
    for z in chosen:
        for e in ball:keys[z^e].append(z)
    for row in keys:row.sort()
    return keys

def factor(G,a,spec):
    spans=spec['blocks'];U=sum(w for _,w in spans);D=off=tr=0
    for h,L in spans:
        if L<2:raise ValueError('signed blocks require at least two bits')
        x,px=center((G>>h)% (1<<L),L);y,py=center((G>>(a+h))% (1<<L),L)
        D+=2+x+y;tr|=(px^py)<<off;off+=L
    D=min(D,U);R=spec.get('radius')
    if R is None:_,q=radius(U,D);R=(q*U).__ceil__()
    if not 0<=R<=U:raise ValueError('invalid Hamming radius')
    keys=ball_tables(U,D,R);ids=[]
    for v in range(1<<U):
        val=pos=0
        for _,L in spans:val|=gray((v>>pos)% (1<<L))<<pos;pos+=L
        ids.append(val)
    return spans,[[keys[i] for i in ids],[keys[i^tr] for i in ids]]
