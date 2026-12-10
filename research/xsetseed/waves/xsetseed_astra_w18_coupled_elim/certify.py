"""Integer transition, product-norm and Bellman checks; rational enclosures for all rates."""
from argparse import ArgumentParser
from fractions import Fraction as F
from collections import Counter
from random import Random
from math import comb, floor
import sys
import json
from adaptive import WAVES, dimension, piece, plan, Elim, band, lin, translation


def entries(B,g):
    Q=1 << B
    return tuple(dimension(v) for v in (Q-g,g,Q-g-1,g+1))


def tables():
    print('B,g,H00,H01,H10,H11')
    for B in (4,5,6):
        for g in range(1 << B):
            print(B,g,*(0 if j is None else 1 << j for j in entries(B,g)),sep=',')


def check_polynomial(positive,negative,equal=False):
    """Coefficients of positive-negative after v=1+s, s>=0."""
    high=max(positive+negative)
    coefficients=[sum(comb(v,k) for v in positive if v>=k)-
                  sum(comb(v,k) for v in negative if v>=k) for k in range(high+1)]
    assert all(c==0 if equal else c>=0 for c in coefficients), (positive,negative,coefficients)


def finite():
    matrices=0; inequalities=0; witnesses=0
    for B in range(1,10):
        Q=1 << B
        for g in range(Q):
            ranks=entries(B,g)
            for i in (0,1):
                for o in (0,1):
                    p=piece(B,g,i,o)
                    assert (None if p is None else len(p[1])) == ranks[2*i+o]
            matrices+=1
            if B<3:
                continue
            for x,y in ((1,0),(0,1),(1,1)):
                for weights in ((1,0),(0,1)):
                    lhs=[ranks[2*i+o]+weights[o] for i,z in enumerate((x,y)) if z
                         for o in (0,1) if ranks[2*i+o] is not None]
                    rhs=[j+1 for j in (2*B-2,2*B-5)]
                    if x==y:
                        rhs += [2*B-2,2*B-5]
                    check_polynomial(rhs,lhs)
                    inequalities+=1
        if B>=3:
            phases=[(5,(1,0),(0,1)),(2,(0,1),(1,0))] if B==3 else [(Q//4+1,(1,0),(1,0))]
            for g,now,nxt in phases:
                ranks=entries(B,g)
                for i in (0,1):
                    check_polynomial([2*B-2+now[i],2*B-5+now[i]],
                                     [ranks[2*i+o]+nxt[o] for o in (0,1)],True)
                    witnesses+=1
    print(f'{matrices} exact matrices, {inequalities} symbolic norm inequalities, {witnesses} witness rows')
    checks=0
    for B in range(2,7):
        for m in range(1,13):
            for D in range(1,1 << min(m,8),2):
                for rows in (m,m+3):
                    f=3 if m>3 else 1
                    args=(B,D,m,m,rows,f)
                    optimal=plan(*args)(0,0,0)[0]
                    assert optimal<=plan(*args,'boundary')(0,0,0)[0]
                    for k in range(m//B+1):
                        assert optimal<=plan(*args,k)(0,0,0)[0]
                    checks+=1
    print(f'{checks} exact Bellman comparisons with boundary and every common depth')

    for n in (24,64):
        D=sum(1 << j for j in range(0,n,2));choose=plan(3,D,n,n,n,1)
        hist=Counter();states=Counter({(0,0):1})
        for depth in range(n//3+1):
            nxt=Counter();g=(D >> (3*depth))%8
            for (ci,R),multiplicity in states.items():
                if choose(depth,ci,R)[1] is not None:hist[depth]+=multiplicity
                else:
                    for co,length in enumerate((8-g-ci,g+ci)):
                        if length:nxt[co,R+dimension(length)]+=multiplicity
            states=nxt
        assert len(hist)>1
        print('extremal Bellman leaves',n,sorted(hist.items()))
    rng=Random(0x18C31)
    cases=points=0
    for n in range(8,17):
        for B in (2,3,4,5,6):
            for policy in ('bellman','boundary',1):
                lo=1;end=n-1;rows=n-4;mask=(1 << n)-1;D=((rng.getrandbits(n-2)|1)<<lo)&mask
                left=[rng.getrandbits(rows) for j in range(n)]
                right=[rng.getrandbits(rows) if j%3 else 0 for j in range(n)]
                labels=[(0,0),(0,1),(1,0)];target=rng.getrandbits(rows)
                ref=[x for x in range(1 << n) if (x%2,x>>end) in labels and
                     lin(left,x)^lin(right,(x+D)&mask)==target]
                got=sorted(translation(n,left,right,target,D,lo,end-lo,labels,rows,[0]*3,B,policy))
                assert got==ref
                cases+=1;points+=1 << n
    print('complete mixed-rank/multiple-exterior target lists',cases,points)


class Interval:
    def __init__(self,lo,hi=None):
        self.lo=F(lo);self.hi=F(lo if hi is None else hi)
        assert self.lo<=self.hi
    def __add__(self,other):
        o=interval(other);return Interval(self.lo+o.lo,self.hi+o.hi)
    __radd__=__add__
    def __neg__(self):return Interval(-self.hi,-self.lo)
    def __sub__(self,other):return self+-interval(other)
    def __rsub__(self,other):return interval(other)+-self
    def __mul__(self,other):
        o=interval(other);vals=[a*b for a in (self.lo,self.hi) for b in (o.lo,o.hi)]
        return Interval(min(vals),max(vals))
    __rmul__=__mul__
    def __truediv__(self,other):
        o=interval(other);assert o.lo*o.hi>0
        return self*Interval(1/o.hi,1/o.lo)
    def __rtruediv__(self,other):return interval(other)/self
    def show(self,precision=10):
        scale=10**precision
        v=floor(self.lo*scale)
        assert self.hi*scale<v+1,(float(self.lo),float(self.hi))
        return f'{v//scale}.{v%scale:0{precision}d}'


def interval(x):return x if isinstance(x,Interval) else Interval(x)


def root(poly):
    a,b=F(1),F(2)
    assert poly(a)<0<poly(b)
    for _ in range(64):
        c=(a+b)/2
        if poly(c)>0:b=c
        else:a=c
    return Interval(a,b)


def natlog(x):
    assert 1<=x<=2
    z=(x-1)/(x+1)
    total=sum(2*z**(2*j+1)/(2*j+1) for j in range(32))
    err=2*z**65/(65*(1-z*z))
    return Interval(total,total+err)


def log2(x):
    x=interval(x)
    def log_point(v):
        k=0
        while v>2:v/=2;k+=1
        while v<1:v*=2;k-=1
        return k+natlog(v)/natlog(F(2))
    return Interval(log_point(x.lo).lo,log_point(x.hi).hi)


def rates():
    lo=log2(root(lambda v:v**5-v**3-1))
    gamma=F(5,3)-log2(3)
    beta3=None
    print('B common-depth adaptive-depth (lower endpoints, interval width 1e-10)')
    for B in (3,4,5,6,10,64):
        mu=B-3+log2(F(9,4))
        common=mu/(3*(mu+gamma))
        hi=log2(root(lambda v:v**(3*B-10)*(v**3+1)**2-(1<<B)))
        alpha=(1-hi)/2
        assert alpha.lo>lo.hi
        print(B,common.show(),alpha.show())
        if B==3:beta3=hi
    print('lower-boundary slope',lo.show(),'upper-boundary slope',beta3.show())
    alpha=(1-beta3)/2
    d=32*(1-1/(2*root(lambda v:v**128-(1<<113))-1))
    C=(d-20)/2
    m=37-C
    limit=F(555,1000)*d
    for s in (7,F(19,2)):
        low=lo*(m-C-s)
        high=alpha*(m-C)-beta3*s
        assert low.lo>high.hi
        exponent=(C+(0 if s==7 else C+s-7)+low)/d
        print('original saddle (e/T=',0 if s==7 else s,')',exponent.show())
    cutoff=(limit+7-2*C-lo*(37-2*C))/(1-lo)
    assert 7<cutoff.lo<cutoff.hi<(10-C).lo
    print('original saddle first-multiplier cutoff',cutoff.show())
    q=7+d
    # When 0<A<z<=t and z-A<=r the integer table has 4z-A variables.
    def chain_rate(e):
        r=e-27;t=e-q;A=64-e-q
        z=(r+t+A/2)/3
        assert A.hi<z.lo and z.hi<t.lo and z.hi-A.lo<interval(r).lo
        return (r+t-z)/d
    for e in (F(34),F(71,2)):
        print('chain e/T',e,'exponent',chain_rate(e).show())
    e=(3*limit+54+F(3,2)*q+32)/F(9,2)
    print('chain arbitrary top-bit cutoff',e.show())
    print('chain simple envelope at a free top half',((32-27+32-q)/d).show())
    assert (chain_rate(e).lo<=F(555,1000)<=chain_rate(e).hi)
    print('saddle free top 32.25T and bottom .15T',((F(129,4)-27+F(129,4)-q+F(3,5))/d).show())
    print('folded half plus 5T',(lo*(d+10)/d).show())
    print('saddle dimension/T',d.show())

def dense_rates():
    # Check the published integer vector against every generated transition, without refitting it.
    folder=WAVES / 'xsetseed_astra_w3_worstcase'
    sys.path.insert(0,str(folder))
    from merged import graph
    from dense import windows
    data=json.loads((folder / 'merged_certificate_4.json').read_text())
    states,edges,weights=graph(4)
    f=data['weights'];num=data['numerator'];den=data['denominator']
    assert num==9602443772 and den==10**10 and min(f)>0 and len(f)==len(states)
    for i in range(len(states)):
        for j in range(8):
            v=sum(f[int(dst)]*int(mult) for dst,mult in zip(edges[i,j],weights[i,j]))
            assert den*v<=8*num*f[i]
    delta=-log2(F(num,den));short=-log2(F(4008,4096))/4
    assert (64-F(149,20)-F(31,25)*delta).hi < F(1412,25)
    assert (64-F(1499,200)-F(6,5)*short).hi < F(113,2)
    print('merged transition inequalities',len(states)*8)
    print('4-column discount',short.show(),'merged discount',delta.show())
    print('window cutoff (4-column)',(F(113,4)+F(5,8)*short).show())
    print('window cutoff (merged)',(F(113,4)+F(5,8)*delta).show())
    checks=0
    for n,r in [*[(n,max(1,round(7.45*n/64))) for n in range(12,65)],(256,30),(640,74)]:
        L,R=windows(n,r);w=(n-r)//2
        for i in range(n-w+1):
            # These columns have at most two bits; ordinary pivot insertion suffices here.
            pivots={}
            for col in L[i:i+w]+R[i:i+w]:
                while col and col.bit_length() in pivots:col^=pivots[col.bit_length()]
                assert col
                pivots[col.bit_length()]=col
            checks+=1
        assert n-len(Elim(L[r:]+R[r:]).order)==r
    print('complete maximum-window rank checks',checks)

if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('part',choices=('tables','finite','rates','dense'))
    part=parser.parse_args().part
    {'tables':tables,'finite':finite,'rates':rates,'dense':dense_rates}[part]()
