"""Exact finite Bellman, digit, matrix and asymptotic rate certificates."""
import argparse
from fractions import Fraction as F
from functools import cache
import sys
from hull import WAVES,Elim,digit_hull,dimension,hull_plan
sys.path.insert(0,str(WAVES / "xsetseed_astra_w18_coupled_elim"))
from certify import interval,log2,root
from transfer import certify
from windows import windows,solve as local_window
from topdigit import solve as global_window
from hull import lin,mix,shifts
from random import Random


def finite_minmax(n,cap):
    unit = 1 << n
    @cache
    def leaf(rem,t):
        return min(unit*((1 << (l//2))+(1 << (l-l//2)))+(1 << (n+rem+t-l))
                   for l in range(rem+1))
    @cache
    def value(rem,word,c,t):
        best = leaf(rem,t)
        for b in range(1,min(cap,rem)+1):
            Q = 1 << b
            d = word%Q+c
            charge = unit+sum(value(rem-b,word >> b,o,t+dimension(size)-b)
                              for o,size in enumerate((Q-d,d)) if size)
            best = min(best,charge)
        return best
    score,word = max((value(n,D,0,0),-D) for D in range(1,1 << n,2))
    alt = sum(1 << j for j in range(0,n,2))
    assert value(n,alt,0,0)==hull_plan(alt,n,n,n,1,cap)(0,0,0)[0]
    return F(score,unit),-word,F(value(n,alt,0,0),unit)


def boundary_matrices():
    # Laurent monomials represented by lists of integer exponents.
    v = root(lambda x:x**5-x**3-1)
    def compare(a,b):
        offset = max(0,-min(a+b+[0]))
        terms = [0]*(max(a+b+[0])+offset+1)
        for group,sign in ((a,1),(b,-1)):
            for j in group:
                terms[j+offset]+=sign
        for j in range(len(terms)-1,4,-1):
            terms[j-2]+=terms[j]
            terms[j-5]+=terms[j]
            terms[j]=0
        value = sum(c*(v.lo if c>=0 else v.hi)**j for j,c in enumerate(terms) if c)
        assert value>=0,(a,b,terms)
    def matmul(a,b):
        return [[[x+y for k in (0,1) for x in a[i][k] for y in b[k][j]]
                 for j in (0,1)] for i in (0,1)]
    def ge(a,b):
        for i in (0,1):
            for j in (0,1):
                compare(a[i][j],b[i][j])
    P = [[[-2],[-4]],[[-3],[-5]]]
    F1 = [[[-2],[-2]],[[-1],[]]]
    H2 = [[[-2],[-4]],[[-3],[-3]]]
    ge(P,matmul(P,P));ge(matmul(P,P),P)
    ge(matmul(F1,P),P);ge(matmul(P,F1),P)
    ge(matmul(F1,F1),P);ge(H2,P)
    print('24 exact boundary-product entries in Q[v]/(v^5-v^3-1)')


def finite():
    boundary_matrices()
    cases = 0
    for b in range(1,9):
        Q = 1 << b
        for g in range(Q):
            for c in (0,1):
                for o in (0,1):
                    local = digit_hull(b,g,c,o)
                    raw = [x|(((x+g+c)%Q) << b) for x in range(Q) if (x+g+c)//Q==o]
                    if not raw:
                        assert local is None
                        continue
                    anchor,dirs = local
                    hull = Elim(dirs)
                    assert len(hull.order)==len(dirs)==dimension(len(raw))
                    assert anchor in raw and all(hull.reduce(x^anchor)[0]==0 for x in raw)
                    cases+=1
    print('nonempty exact digit hulls',cases)
    tails = 0
    for b in range(3,129):
        Q = 1 << b
        for first in (0,1):
            g = sum(1 << j for j in range(b) if (first^(j&1)))
            for ci in (0,1):
                for co in (0,1):
                    lo = g+ci
                    size = lo if co else Q-lo
                    active = ci!=first
                    heavy = co==(first^((b-1)&1))
                    assert dimension(size)==2*b-2-int(not active)-2*int(not heavy)
                    tails+=1
    print('exact alternating entry formulas at widths 3 through 128',tails)
    for n in (8,12,16):
        for cap in (2,5):
            worst,D,alt = finite_minmax(n,cap)
            print('finite',n,cap,worst,hex(D),alt)
    checks = 0
    for n in [*range(12,65),128,256,640]:
        p = min(range(1,n//3+1),key=lambda j:(int((n-j)%2!=0),abs(10*j-n)))
        l,r = windows(n,p)
        w = (n-p)//2
        for j in range(n-w+1):
            pivots = {}
            for x in l[j:j+w]+r[j:j+w]:
                while x and x.bit_length() in pivots:
                    x ^= pivots[x.bit_length()]
                assert x
                pivots[x.bit_length()] = x
            checks+=1
        assert n-len(Elim(l[p:]+r[p:]).order)==p
    print('full joint-rank maximum windows',checks)
    for p in range(6,31,2):
        Q = 1 << p
        k = Q//2+1
        h = 1 << (p//2)
        assert all(abs((k*d+Q//2)%Q-Q//2)>h for d in range(1,h+1,2))
        assert 2*k%Q==2
    print('odd-denominator square-box counterexamples at all even precisions 6 through 30')
    n = 144
    N = 1 << n
    l,r = windows(n,4)
    rng = Random(n)
    k1,k2,G = rng.getrandbits(n)|1,rng.getrandbits(n)|1,rng.getrandbits(n)
    sites = [5,14,59,64,74,125,130,139]
    free = sum(1 << i for i in sites)
    base = rng.getrandbits(n)&~free
    raw = [base|lin([1 << i for i in sites],x) for x in range(1 << len(sites))]
    def direct(u):
        return lin(l,mix(u,n,k1,k2))^lin(r,mix(u+G,n,k1,k2))
    target = direct(raw[75])
    ref = sorted(u for u in raw if direct(u)==target)
    for j in (0,2):
        assert sorted(global_window(n,k1,k2,G,l,r,target,4,12,6,[0]*4,base,free,j))==ref
    assert sorted(local_window(n,k1,k2,G,l,r,target,4,20,2,[0]*7,base,free))==ref
    print('three 144-bit physical lists on a 256-point raw section, including 72-bit table keys')



def large(*a):
    return type(interval(0))(max(interval(x).lo for x in a),max(interval(x).hi for x in a))


def small(*a):
    return -large(*[-interval(x) for x in a])


def rates():
    v0 = root(lambda v:v**5-v**3-1)
    v1 = root(lambda v:1-2*v*(2-v)**2)
    a0,b1 = log2(v0),log2(v1)
    a1 = (1-b1)/2
    print('upper strip slopes alpha0, alpha1, beta1',*(x.show() for x in (a0,a1,b1)))
    assert F(1,3)>a0.hi>a0.lo>a1.hi and F(1,3)<b1.lo<b1.hi<1
    assert 1+1/v0.hi>v0.hi**2 and 1+v0.lo>v0.hi**2
    d = 32*(1-1/(2*root(lambda v:v**128-(1 << 113))-1))
    q,m = 7+d,30-d
    goal = F(555,1000)*d
    old = (1-log2(root(lambda v:(v**3+1)**2-8*v)))/2
    print('previous fixed 3 and strict gain',old.show(),(old-a0).show())
    jcross = (a0-a1)/(b1-a1)
    print('cyclic j/n where upper boundary takes over',jcross.show())
    def fold(e):
        t = d-32+2*e
        return large(a0*(32+t),a1*32+b1*t)/d
    emax = (goal/a0-d)/2
    assert (32*a1+b1*(d-32+2*emax)).hi<goal.lo
    print('fold upper half K1, top 8T K2',fold(8).show(),'cutoff',emax.show())
    print('saddle dimension/T',d.show())
    for e,eta,z in [(F(129,4),F(9,4),F(4328,1000)),(34,F(3,2),F(4392,1000)),
                    (35,1,F(4392,1000)),(36,F(1,2),F(4392,1000)),
                    (37,0,F(4392,1000)),(F(371,10),0,F(4403,1000))]:
        p = 64-e
        g,h = large(0,q-p),large(0,p-q)
        t = e-q
        j0 = min(eta,max(0,p-27))
        half = (2*z+2*small(z,m+eta)+large(0,z-h)+g+eta+j0)/2
        E = large(half,g+eta,j0,m+t+2*eta-z-small(z,m))
        assert E.hi<goal.lo and z<t.lo and z<m.lo and g.hi+z<q.lo
        assert m.hi+eta<=min(p,27)
        print('chain e eta z E/d',e,eta,z,(E/d).show())
    # In the p<=q, unit-low branch z=(2(m+t)-g)/9 balances both charges.
    g = (9*goal-5*(m+64-2*q))/7
    cutoff = 64-q+g
    z = (2*(m+64-2*q+g)-g)/9
    assert 0<g.lo and g.hi<z.lo and z.hi<m.lo and (q-g).hi<27
    print('chain arbitrary top-bit cutoff',cutoff.show())
    d2,d3 = [-log2(certify(l,5)[1]) for l in (2,3)]
    hb = F(5,2)/(2-d3)
    ha = (F(105,2)+7*hb)/6
    r = F(15,2)-4*d3-(ha-4)*d2
    print('two and three lane discounts',d2.show(),d3.show())
    print('three-run witness bound and sufficient index overhead',
          (64-(30+10*d2)/(4+d2)).show(),(d2/3).show())
    print('limiting hB,hA,r,w',*(x.show() for x in (hb,ha,r,(64-r)/2)))
    r,ha,hb = F(28,5),10,F(5,4)
    A = 4+2*ha-3*hb
    cand = 64-r-4*d3-(ha-4)*d2
    follow = 54+(2-d3)*hb
    run = large(A+4*(ha-hb),64-A,A+3*r,cand,follow,54)
    assert run.hi<F(113,2) and (cand-follow).lo>0
    print('w=29.2T first, second, total',cand.show(),follow.show(),run.show())
    def top_cost(w,h,extra):
        w,h,extra = map(F,(w,h,extra))
        r = 64-2*w
        save = 4*d3+(h-4)*d2
        e = 37-h
        assert 4<h/2<h<=27 and r<=e<=(64+r)/2 and e+w+extra<=64 and extra<=h
        return large(2*h+3*extra,64-h,h+3*r,64-r-save,27+2*h-save-extra)
    for w,h,x in ((30,16,0),(F(301,10),F(33,2),0),(F(61,2),F(39,2),F(51,10)),
                  (F(3053,100),F(98,5),F(26,5))):
        val=top_cost(w,h,x)
        assert val.hi<F(113,2)
        print('global digit w h extra E',w,h,x,val.show())
    h=(F(59,2)+4*d3-4*d2)/(2-d2)
    r=F(15,2)-4*d3-(h-4)*d2
    print('simple global cutoff h,w',h.show(),((64-r)/2).show())
    h=(F(113,6)+F(59,2)+4*d3-4*d2)/(F(8,3)-d2)
    x=(F(113,2)-2*h)/3
    r=F(15,2)-4*d3-(h-4)*d2
    assert 4<(h/2).lo and h.hi<27 and (64-h).hi<F(113,2) and (h+3*r).hi<F(113,2)
    assert (37-h+(64-r)/2+x).hi<64 and (37-h-r).lo>0
    print('coupled global cutoff h,extra,w',h.show(),x.show(),((64-r)/2).show())
    # At the limiting cuts all geometric side conditions and nonbinding costs are strict.
    hB = F(5,2)/(2-d3); hA = (F(105,2)+7*hB)/6
    r = F(15,2)-4*d3-(hA-4)*d2
    A = 4+2*hA-3*hB
    assert (64-A).hi<F(113,2) and (A+3*r).hi<F(113,2)
    assert hA.hi<27 and 4<hA.lo and 0<hB.lo<hB.hi<4
    e0=(64+r)/2
    assert r.hi<37-hA.hi<e0.lo<e0.hi<37-hB.hi
    assert (r+37-e0).hi<min(37-hA.hi,(64-r.hi)/2)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('finite','rates'))
    args=p.parse_args()
    (finite if args.mode=='finite' else rates)()
