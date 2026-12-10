"""Exact finite identities, rational cuts, and decimal evaluations of the algebraic exponents."""
from decimal import Decimal as D, getcontext
from fractions import Fraction as F
from itertools import product
from random import Random

from paired import chart
from primitives import invshift, shifts
from trace import carry_histogram, cubes, rays, stride_bound

getcontext().prec=65
rng=Random(1987)


def root(fn):
    l,h=D(1),D(2)
    for _ in range(200):
        mid=(l+h)/2
        if fn(mid)>0: h=mid
        else: l=mid
    return (l+h)/2


def eligible(n,g,m):
    a,_=shifts(n)
    s=n-m
    mask=(1<<n)-1
    bottom=(1<<(n-1))-1
    size=0
    for word in range(1<<m):
        B=invshift(word<<s,a,n)
        rem=(B-g)&mask
        if rem&1 or (rem>>1)&~B: continue
        size+=1<<(n-(B&bottom).bit_count())
    return size


def physical():
    sizes=trans=affine=0
    for n in range(3,10):
        a,b=shifts(n)
        mask=(1<<n)-1
        for g in range(mask+1):
            tall=[0]*(min(a,b)+1)
            for u in range(1<<n):
                v=(u+g)&mask
                diff=(v^(v>>a))^(u^(u>>a))
                for m in range(1,len(tall)):
                    tall[m]+= not (diff&((1<<(n-m))-1))
            for m in range(1,len(tall)):
                assert tall[m]==eligible(n,g,m)
                sizes+=1
            actual_hist=[0]*(n+1)
            for base,B in cubes(n,g):
                actual_hist[B.bit_count()]+=1
                D0,r=rays(n,base,B)
                h=sum(w for c,w in r)
                assert h<=B.bit_count()+max(0,n-2*a)
                actual=set()
                free=mask^B
                u=free
                while True:
                    x=base|u
                    y=(x+g)&mask
                    actual.add(((y^(y>>a))-(x^(x>>a)))&mask)
                    if not u:break
                    u=(u-1)&free
                expected={D0}
                for c,w in r: expected={(v+c*j)&mask for v in expected for j in range(1<<w)}
                assert actual==expected
                affine+=1
            assert actual_hist==carry_histogram(n,g)
            assert sum(count<<(n-t) for t,count in enumerate(actual_hist))==1<<n
            assert stride_bound(n,g)<=1<<n
    for m in range(1,7):
        size=1<<m
        for z0 in range(size):
            actual={(((z+z0)%size)^c)-(z^c) for z in range(size) for c in range(size)}
            step=z0&-z0
            expect={0} if not z0 else set(range(step-size,size,2*step))
            assert actual==expect
            trans+=1
    return sizes,affine,trans


def coupled():
    checked=0
    for u in range(1,5):
        K=1<<u
        for h in range(u+1):
            masks=list(product(range(K),range(1<<h)))
            for _ in range(60):
                l0,r0=rng.randrange(K),rng.randrange(K)
                l=rng.choice(masks)
                H=rng.sample(masks,rng.randint(1,len(masks)))
                def delta(z,m,origin):
                    return (z-origin,(z^m[0])-(origin^m[0]),
                            ((z>>(u-h))^m[1])-((origin>>(u-h))^m[1]))
                left=[delta(q,l,l0) for q in range(K)]
                target={tuple(a-b for a,b in zip(delta(K-1-r0,j,r0),z)) for j in H for z in left}
                assert len(target)==K*len(H)
                checked+=1
    return checked


def normalized_products():
    ncheck=0
    for u in range(1,6):
        K=1<<u
        for r in range(1,2*K,2):
            for base in range(K):
                z0=(-base*pow(r,-1,K))%K
                z1=((K-1-base)*pow(r,-1,K))%K
                assert (base+r*z0)%K==0 and (base+r*z1)%K==K-1
                for m in range(K):
                    d=(((base+r*z1)^m)-((base+r*z0)^m))%K
                    assert d==(K-1-2*m)%K
                ncheck+=1
    return ncheck


def faces():
    checked=0
    for k in range(1,5):
        K=1<<k
        for l in range(K):
            for _ in range(12):
                H=rng.sample(range(K),rng.randint(1,K))
                total=set()
                for h in H:
                    s,t=rng.randrange(K),rng.randrange(K)
                    for x,y in product(range(K),repeat=2):
                        total.add((((x&~h)-(y&~l)+s)%K,((x&h)-(y&l)+t)%K))
                assert len(total)>=K*len(H)
                checked+=1
    return checked


def lattice():
    checked=0
    for k in (1,2,3):
        K=1<<k
        B=1<<(k+2)
        mod=B*B
        for w in (2,4,8):
            for x,y in product(range(-K,K+1),repeat=2):
                d=(x+B*y)%mod
                if not d: continue
                v=d&-d
                count=sum(min((i*d)%mod,(-i*d)%mod)<=w for i in range(1,mod,2))
                exact=sum(min(t,mod-t)<=w for t in range(v,mod,2*v))*v
                assert count==exact and count<=2*w
                checked+=1
    return checked


def periodic(lower,upper):
    return sum(int((lower if i<30 else upper)[(i if i<30 else i-30)%len(lower if i<30 else upper)])<<i for i in range(64))


def rates():
    log2=lambda x:x.ln()/D(2).ln()
    alpha=log2(root(lambda x:x**5-x**3-1))
    delta=D(32)*(1-1/(2*(D(2)**(D(113)/128))-1))
    A=D(111)/200*delta
    C=(delta-20)/2
    print('alpha',f'{alpha:.12f}')
    for d in (delta,D(24),D(26)):
        m=30-d
        print('parent',f'{d:.10f}',f'{m+alpha*(27+m):.10f}',f'{(m+alpha*(27+m))/(2*d):.10f}')
    print('unit24',f'{3+alpha*23:.10f}',f'{(3+alpha*23)/24:.10f}')
    print('fixed32',f'{2+alpha*29:.10f}',f'{(2+alpha*29)/32:.10f}',f'{(2+alpha*29)/58:.10f}')
    e,z,l=map(D,('36.08','18.05','9.02'))
    charges=[2*C+z-7,2*C+2*l-7,delta+3*e-3*z-l-54-C]
    assert max(charges)<A
    print('folded',*(f'{x:.10f}' for x in charges),f'{max(charges)/delta:.10f}')
    z=A+7-2*C
    e=(A+54+C-delta+3*z+z/2)/3
    print('folded-endpoint',f'{e:.12f}',f'{2*e:.12f}')
    assert F(46)+F(33,2)/3==64-F(25,2)==F(103,2)
    assert F(46)+F(2,3)*(F(46,5)+4)==64-F(46,5)==F(274,5)
    for j in range(1,32):
        u=F(j,512)
        h=u/8
        k=F(15,2)-F(25,32)*u
        t=max(64-k-u,34+3*k+2*u+h)
        assert t==F(113,2)-F(7,32)*u
        assert 64-k-(54-u+h)==F(5,2)+F(53,32)*u
    for eta in (F(1,200),F(1,40)):
        for spill in (F(0),F(1,10000)):
            u=4*eta+spill
            k=F(15,2)+eta-u
            s=54-4*eta
            time=F(113,2)-eta
            assert 64-k-u==34+3*k+2*u+spill==time
            print('unit-band',time,u,k,s,spill,64-k-s)
    for typ in [('001','010'),('0001','0010'),('01','001'),('0','01'),('0','10')]:
        result=eligible(64,periodic(*typ),10)
        assert not result
        print('high-stratum',*typ,result)
    G,base,B,sites=chart(64,2,28)
    assert sites.bit_count()==32 and B.bit_count()==6
    print('native-32',hex(G),hex(B),hex(sites))
    print('exact controls',*physical(),coupled(),normalized_products(),faces(),lattice())


if __name__=='__main__': rates()
