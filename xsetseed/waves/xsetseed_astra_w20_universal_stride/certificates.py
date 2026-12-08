"""Certify local incidences, four-carry transitions, positive iid rate and physical split."""
from collections import Counter
from fractions import Fraction as Q
from itertools import product
from local import *
from bounds import outward
from markers import raw_rows,rows


def audit(seeds):
    for L,s,t,k,good in seeds:
        keys=split_factor(L,s,t,k,good);R=rows(L,s,t) if L>=7 else raw_rows(L,s,t)
        bucket={}
        for y,labels in enumerate(keys[1]):
            for label in labels:bucket[label]=bucket.get(label,0)|(1<<y)
        for x,edges in enumerate(R):
            seen=0
            for label in keys[0][x]:seen|=bucket[label]
            assert not edges&~seen
        E=sum(map(len,lower_rows(k,s,t,good)))
        assert moments(keys)==seam_mom(L,k,E)


def counts():
    from midpoint import constant_neighbors
    seeds=[]
    for L in range(3,7):
        for k in range(1,L-1):
            q=1<<(L-k-2)
            for c in range(4):
                # Include all compatible high affine shears and sampled independent low offsets.
                for x,y in product(range(4),repeat=2):
                    if (x^y)&1:continue
                    for low in (0,(1<<k)-1):
                        s=((x*q-(c&1))%(4*q))*(1<<k)+low
                        t=((y*q-(c>>1))%(4*q))*(1<<k)+(low^((1<<k)-1))
                        seeds.append((L,s,t,k,c))
    seeds.extend([(10,0,0,5,0),(10,0x3ff,0,5,1)])
    audit(seeds)
    for L in range(3,19):
        N=1<<L;E=normalized_projected_edges(L)
        assert E==(3*L-3)*N//2+2
        if L<=11:assert E==sum(len({z//2 for z in constant_neighbors(x,L)}) for x in range(N))
    m=moments(split_factor(10,0,0,5,0));assert m==(2,3,Q(1,16));assert (m[0]*m[1])**3*m[2]**2==Q(27,32)
    print('full seam relation and moment certificates:',len(seeds));print('ten-bit squared objective',Q(27,32))


def iid():
    gains={6:(Q(0),Q(0))};lo=hi=Q(0)
    for L in range(7,19):
        val,choice,m=clean_choices(L);gains[L]=val
        if choice[0]=='midpoint':
            _,A,B=certified(L);assert A-B<=L
        else:assert (m[0]*m[1])<=m[2]**2*4**L
        print('block',L,choice[0],choice[1],outward(*val,11))
    for r in range(5,17):
        w=Q(62,25)*Q(3,4)**2*(1-Q(1,4)**4)**2*Q(1,4)**(r-1)
        lo+=w*(2*gains[r+1][0]+gains[r+2][0])/3
        hi+=w*(2*gains[r+1][1]+gains[r+2][1])/3
    length=sum(Q(62,25)*Q(3,4)**2*(1-Q(1,4)**4)**2*Q(1,4)**(r-1)*(3*r+4)/3 for r in range(5,17));assert length/4<Q(1,50)
    print('upper limiting occupied width per T',outward(length,length,12));print('iid improvement per T',outward(lo,hi,15));assert lo>Q(6,10**5)


def signed_checks():
    from census import budget
    cases=0;radii=[]
    for L in range(2,17):
        N=1<<L
        for g in range(N):
            weight,translation=signed.center(g,L)
            assert weight==budget(g,L)
            if L<=8:
                for x in range(N):
                    for carry in (0,1):
                        delta=signed.gray(x)^signed.gray((x+g+carry)%N)^translation
                        assert delta.bit_count()<=1+weight
                        cases+=1
        for r in range(2,(L-1)//5+1):
            saving,radius=signed.radius(L,r)
            assert saving>0
            radii.append((L,r,str(radius)))
    print('signed one-limb checks',cases,'certified (L,r,radius)',radii)


def asymmetric_cuts():
    from random import Random
    rng=Random(20003);cases=0
    for n in range(5,9):
        N=1<<n
        for kind in ('dense','singular'):
            if kind=='dense':
                cols=[[1<<i for i in range(n)],[rng.randrange(N) for i in range(n)]]
            else:
                cols=[[1<<i if i%2 else 0 for i in range(n)],[0 if i%2 else 1<<i for i in range(n)]]
            lut=[[w19.lin(side,x) for x in range(N)] for side in cols]
            for k in range(2,n-1):
                mul=lambda x,y: int((x^y)&1==0)+int((x+2*y)%(1<<k)<3)
                for t in (0,rng.randrange(N)):
                    oracle=sum(mul(x,y) for x in range(N) for y in range(N) if lut[0][x]^lut[1][y]==t)
                    for a,b in ((k,k),(k,n-1),(n-1,k)):
                        high=Counter(lut[0][x<<a]^lut[1][y<<b] for x in range(1<<(n-a)) for y in range(1<<(n-b)))
                        lifts=sum(mul(x,y)*high[t^lut[0][x]^lut[1][y]] for x in range(1<<a) for y in range(1<<b))
                        assert lifts==oracle
                        cases+=1
    print('asymmetric/common-cut weighted lift counts',cases)


def displacement(n,a,G,u):
    w = (u + G) % (1 << n)
    return ((w ^ (w >> a)) - (u ^ (u >> a))) % (1 << (n - a))


def displacement_witness(n,a,G,d):
    """Realize any residue with valuation nu(G)-a when the lower stride limb is zero."""
    if not (a < n <= 3*a and 0 < G < 1 << n and G % (1 << a) == 0):
        raise ValueError('invalid zero-limb instance')
    j = (G & -G).bit_length() - 1 - a
    if not (0 <= d < 1 << (n-a) and (d & -d) == 1 << j):
        raise ValueError('wrong displacement class')
    h = n - a - j
    target = d >> j
    width = min(a, h)
    mask = (1 << width) - 1
    upper_stride = (G >> (a+j)) & mask
    y = ((-1 - upper_stride) // 2) % (1 << (width-1))
    x = ((mask - (target & mask)) // 2) ^ y
    seed = x | (y << a)
    if h > a:
        def mismatches(bit):
            return ((displacement(n-j, a, G >> j, seed) ^ target) >> bit) & 1

        # The other lower-limb preimage exchanges the borrow into bit a.
        if mismatches(a):
            seed ^= 1 << (a-1)
        for i in range(h-a-1):
            if mismatches(a+1+i):
                seed ^= 1 << (2*a+i)
    return seed << j


def zero_lower_limb():
    from random import Random
    rng=Random(20004);complete=small_points=samples=native=0
    for a in range(2,5):
        for m in range(1,2*a+1):
            n=a+m
            for s in range(1,1<<m):
                G=s<<a;unit=s&-s;want=range(unit,1<<m,2*unit)
                assert {displacement(n,a,G,u) for u in range(1<<n)}==set(want)
                assert all(displacement(n,a,G,displacement_witness(n,a,G,d))==d for d in want)
                complete+=1;small_points+=1<<n
    for n in [*range(12,25),64]:
        a,_=shifts(n);m=n-a;alt=sum(1<<i for i in range(0,m,2))
        offsets=[alt,alt^((1<<m)-1)]+[((rng.getrandbits(m-j)|1)<<j) for j in range(m)]
        for s in offsets:
            G=s<<a;unit=s&-s
            for _ in range(24):
                d=((rng.randrange((1<<m)//(2*unit))*2)+1)*unit
                assert displacement(n,a,G,displacement_witness(n,a,G,d))==d
                samples+=1;native+=n==64
    print('exact zero-limb spectra',complete,'exhaustive strides',small_points,'raw seeds and',samples,'additional witnesses including',native,'native')


def short():
    cases=0
    for n in range(8,13):
        N=1<<n;a,_=shifts(n)
        for h in (0,1):
            for c in (1,2,3):
                for d in (1,(1<<(a+h))-1,1<<(a+h-1),((1<<(a+h))-1)//3):
                    if d>=N//2:continue
                    for u in range(N):
                        v=u^(u>>a);u2=(u+d)%N;w=u2^(u2>>a)
                        z=a+h+c
                        if u>>z !=u2>>z:
                            q=1<<c;res=((v>>h)+(w>>h))%q
                            assert res in {((d>>h)-1+b)%q for b in (range(2) if h else (0,))}
                        else:assert abs(w-v)<1<<z
                        cases+=1
    print('physical dichotomy cases',cases)

def repeat_check():
    from repeated import run,passes,marker_passes
    from random import Random
    n=14;N=1<<n;a,b=shifts(n);rng=Random(6001);k1,k2=77,347;G=0
    plant=rng.randrange(N);x=w19.mix(plant,n,k1,k2);rows=[[1<<j,rng.randrange(N)] for j in range(n)]
    for row in rows:row.append(((row[0]&x).bit_count()^(row[1]&x).bit_count())&1)
    instance=dict(n=n,K1=k1,K2=k2,G=G,rows=rows)
    ref=[u for u in range(N) if all((((l^r)&w19.mix(u,n,k1,k2)).bit_count()&1)==t for l,r,t in rows)]
    for plan in [passes(n,G,0,7,7,end=7),marker_passes(n,a,b,4,[[0,2],[2,2]],2,3)]:
        # Full-output cuts expose the whole finite test dictionary.
        forced=[(0,items) for g,items in plan];assert run(instance,forced)==ref==run(instance,forced,True)
    print('two repeat-planner unions in both implementations')

if __name__=='__main__':counts();iid();signed_checks();asymmetric_cuts();zero_lower_limb();short();repeat_check()
