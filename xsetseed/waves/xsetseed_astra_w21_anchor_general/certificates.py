"""Exact binary-matrix counts, finite checks and rational asymptotic enclosures."""
from collections import Counter
from fractions import Fraction as F
from itertools import permutations
from prior import Elim, lin
from rates import alpha,beta,beta0,d,goal,high,upper


def ordered(n,k):
    if k>n:
        return 0
    out=1
    for i in range(k):
        out *= (1<<n)-(1<<i)
    return out


def choose(n,k):
    return ordered(n,k)//ordered(k,k)


def joint(n,al,ah,bl,bh):
    """Joint intersection nullities for disjoint coordinate sets on both sides."""
    assert al+bl<=n and ah+bh<=n
    total=ordered(n,n)
    counts={}
    for i in reversed(range(min(al,ah)+1)):
        for j in reversed(range(min(bl,bh)+1)):
            moment=F(total*choose(ah,i)*choose(bh,j)*ordered(al,i)*ordered(bl,j),ordered(n,i+j))
            assert moment.denominator==1
            count=int(moment)-sum(v*choose(x,i)*choose(y,j) for (x,y),v in counts.items())
            assert count>=0
            counts[i,j]=count
    assert sum(counts.values())==total
    return counts


def rank(cols):
    return len(Elim(cols).order)


def rank_checks():
    for n in (2,3,4):
        cases={(1,1,1,1),(n-1,1,1,n-1),(n//2,n//2,n//2,n//2)}
        observed={c:Counter() for c in cases}
        for R in permutations(range(1,1<<n),n):
            if rank(R)<n:
                continue
            for al,ah,bl,bh in cases:
                x=al+ah-rank(list(R[:al])+[1<<p for p in range(ah)])
                y=bl+bh-rank(list(R[al:al+bl])+[1<<p for p in range(ah,ah+bh)])
                observed[al,ah,bl,bh][x,y]+=1
        for c,hist in observed.items():
            assert Counter(joint(n,*c))==hist
        print('GL',n,ordered(n,n),'joint laws',len(cases))
    n,g,h=64,9,4
    w=g-h
    law=joint(n,n-g,w,w,n-g)
    total=ordered(n,n)
    # Largest acceptable ranks are 56, i.e. deficiencies >=4 in each 60-coordinate projection.
    probability=F(sum(v for (x,y),v in law.items() if n-h-x<=56 and n-h-y<=56),total)
    k=probability.denominator.bit_length()-probability.numerator.bit_length()
    while probability*(1<<k)>1:
        k-=1
    assert F(1,1<<(k+1))<probability<=F(1,1<<k)
    print('GL64 at (g,h)=(9,4), both ranks <=56, probability in (2^-%s,2^-%s]'%(k+1,k))


def rate_checks():
    print('d/T',d.show(),'goal/T',goal.show())
    for eps in (F(1,10),F(1),F(5,2)):
        g=F(15,2)+eps
        h=F(15,2)-3*eps
        assert 64-g==34+2*g+h==F(113,2)-eps and g-h==4*eps
        print('anchor gain, g,h, crossed defect/T',eps,g,h,4*eps)
    delta=F(15369776,18653515)
    # delta_2 > 1/4, with integer arithmetic.
    assert 2*delta**4<1
    g=F(151,20)
    assert 2*g+g+34-F(1,4)<F(113,2) and 64-g==F(1129,20)
    print('tag with g=7.55T,e=T, zero private tag rank, rate/T <=',64-g)
    c=(d-20)/2
    for e1,e2,z in [(32,27,16),(32,32,18),(F('32.06'),F('32.06'),F('18.05'))]:
        p,p2=64-e1,64-e2
        end=p+z
        r=end-p2
        f=2*c+high(z,r)-7
        h=64-end
        blind=high(0,37-p2)
        Q=64-2*(h+blind)
        U=h-f
        X=d-f+h-Q
        rate=f+high(0,(U+X)/3,X)
        assert z>=7 and max(r,z)<27 and p>=27+c.hi and 27+r<=end
        assert rate.hi<goal.lo
        print('folded independent upper widths, exterior, direct rate/T, power of H',e1,e2,f.show(),upper(rate),upper(rate/d))
    # Unconstrained K2, with a pure fixed first-shift digit in the paired chart.
    q=7+d
    v=64-q
    for c in (F(0),F('1.5')):
        width=33-c
        r=4+c
        cost=c+high(alpha*(v-r),beta0*v-beta*r)
        assert cost.hi<goal.lo and width>=27 and 4+width+c>=37
        print('paired all K2, free upper K1, rate/T, power of H',64-width,upper(cost),upper(cost/d))
    end=(goal-alpha*(v-4))/(1-alpha)
    print('paired all K2 and approached independent upper K1/T',(31+end).show())
    assert (end+beta0*v-beta*(4+end)).hi<goal.lo
    from digit_spectrum import certificate
    weight,denom=certificate()
    gamma=F(69,1000)
    print('12-bit sum of certified weights, divisor, mean saving per bit >=',weight,denom,gamma)
    c=F(43,25)
    cost=high(c+alpha*(v-4-c)-gamma*c,2*c+beta0*(v-c)-4*beta)
    assert cost.hi<goal.lo
    # The more conservative second tilt holds for every individual label.
    end=(goal-alpha*(v-4))/(1-alpha-gamma)
    assert (2*end+beta0*(v-end)-4*beta).hi<goal.lo
    print('paired independent upper K1/K2 widths, joint, rate/T, power of H',31+c,64,95+c,upper(cost),upper(cost/d))
    print('paired all-K2 approached joint width/T',(95+end).show())
    # At f=A choose equal e1=e2 and z such that the direct leaf has U+X=0.
    z=goal+7-2*((d-20)/2)
    E=(64+2*goal+4*z+54-d)/6
    print('folded equal-band approached total/T',(2*E).show())


if __name__=='__main__':
    rank_checks()
    rate_checks()
