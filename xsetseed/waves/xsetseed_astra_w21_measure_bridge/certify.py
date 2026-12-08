"""Exact arithmetic checks for the rate, collision, carry and dilation arguments."""
import math
from fractions import Fraction as Q
from itertools import combinations

from solve import center, fib_masks, lane_masks, mask, short_multiple


def rates():
    baseline=Q('56.5')
    for u in (Q(1),Q(1,4),Q(1,64)):
        k=Q('7.5')-2*u+u/40
        g,x,t=u/5,u/20,3*u
        s=54-Q('7.25')*u
        p=64-k-s
        build,candidates=64-k-2*u,34+3*k+5*u+3*g+4*x
        entropy=(Q('.18')+Q('.2')+Q('.05'))*u
        assert build==baseline-u/40 and candidates==baseline-u/8
        assert p-entropy==Q('2.5')+Q('8.795')*u
        assert s>=37 and s+2*t+g+u<=54 and u+g<t and x+g+t<p
        print(f'bands u={u} p={p} deficit={p-entropy} build={build} candidates={candidates}')
    k,x,alpha,visible=Q('7.95'),Q('7.70'),Q('.44'),Q(2)
    assert Q(37,6)**2 > 6*Q(37,6)+1 and Q(37,6)**25 < 2**66
    build=64-k+alpha*visible/2
    candidates=34+2*k+x-(1-alpha)*visible
    assert k+visible<=10 and build==Q('56.49') and candidates==Q('56.48') and 30-3*x==Q('6.90')
    print(f'six-site runs deficit={30-3*x} build={build} candidates={candidates}')
    ell,d,P=Q('4.5'),Q(21),Q('13.5')
    assert 64-2*ell==max(34+d,37+P+ell)==55
    print('full joint digit=27 build=55 candidates=55 first-inverse count exponent=21')


def collisions(b,X,K):
    B=1<<b
    used=set()
    descriptions=0
    for q in range((X//2)|1,X,2):
        inv=pow(q,-1,B)
        for h in range(1,q+1):
            if math.gcd(q,h)!=1:
                continue
            for a in range(1,B,2):
                for j in range(K):
                    C=(a*h-(a*q//B)+j)*inv%B
                    I=a+B*C
                    assert I*(q-B*h)%(B*B)==(a*q%B)+B*j
                    used.add(I)
                    descriptions+=1
    print(f'retained b={b} X={X} K={K} descriptions={descriptions} distinct={len(used)}')


def energy():
    tested=0
    for p in (4,5,6):
        m=1<<p
        for D in ({0,1,4,5},{0,1,m//4,m//2},{2,5,7,11}):
            for w in (2,3,4):
                expected=0
                for I in range(1,m,2):
                    counts=[0]*m
                    for d in D:
                        for j in range(w):
                            counts[(I*d+j)%m]+=1
                    mass=sum(counts)
                    squares=sum(x*x for x in counts)
                    assert mass*mass<=sum(bool(x) for x in counts)*squares
                    expected+=squares-mass
                assert expected<=4*len(D)*(len(D)-1)*w*w
                for i,j in combinations(D,2):
                    actual=sum(abs(center(I*(i-j),m))<w for I in range(1,m,2))
                    assert actual <= 2*w
                tested+=1
    print(f'geometric energy finite boxes={tested}')


def carries():
    checked=0
    fib=[1,2]
    for _ in range(12):
        fib.append(sum(fib[-2:]))
    for w in range(1,10):
        N=1<<w
        for t in range(N):
            expected={y^((y+t+c)%N) for y in range(N) for c in (0,1)}
            assert expected==lane_masks(t,w) and len(expected)<=fib[w]
            if ((t^(t>>1))&mask(w-1))==mask(w-1):
                assert expected==set(fib_masks(w))
            checked+=1
    print(f'one-lane carry languages checked={checked}')

def correlated_digits():
    for k in range(1,6):
        N=1<<k
        total=0
        for a in range(N):
            for b in range(N):
                differences={(u-v,(u^a)-(v^b)) for u in range(N) for v in range(N)}
                different=(a^b).bit_count()
                assert len(differences)<=3**(k-different)*4**different
                total+=len(differences)
        assert Q(total,N*N)<=Q(7,2)**k
    print(f'paired digit vectors width={k} total={total} mask pairs={N*N}')


def dilations():
    cases=0
    for b in range(2,14):
        B=1<<b
        bound=math.isqrt(B-1)+1
        for r in range(1,B,2):
            p=short_multiple(r,b)
            assert 1<=p<=bound and abs(center(p*r,B))<=bound
            cases+=1
    n,b=16,7
    B=1<<b
    for r in (1,53,65,99,125):
        p=short_multiple(r,b)
        power=p & -p
        bound=math.isqrt(B-1)+1
        uppers=[t for t in range(B) if abs(center(p*t,B))<=bound]
        assert len(uppers)==power*(2*(bound//power)+1) and r in uppers
        mod=(1<<n)//power
        answers=set()
        for den in range(1,128//power,2):
            I=(p//power)*pow(den,-1,mod)%mod
            for hi in range(power):
                inv=I+hi*mod
                assert inv & 1 and (power*den*inv-p)%(1<<n)==0
                assert inv not in answers
                answers.add(inv)
        assert len(answers)==64
    print(f'dyadic Dirichlet digits checked={cases} distinct-lift witnesses={5*64}')


if __name__=='__main__':
    rates()
    collisions(11,16,4)
    collisions(13,23,5)
    energy()
    carries()
    correlated_digits()
    dilations()
