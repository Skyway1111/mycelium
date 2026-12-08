"""Exact dual certificates, finite carry projections and input-facing controls."""
import csv
import json
import subprocess
import sys
from fractions import Fraction as F
from itertools import product
from math import gcd
from pathlib import Path
from bridge import band, closure, compile_chart, mask, resolve, runs

HERE=Path(__file__).resolve().parent
BUDGET=F(113,2)
BASE=F(15,2)


def affine_identity(dim, f):
    # An affine polynomial vanishes iff it vanishes at zero and all unit vectors.
    for i in range(-1,dim):
        assert f(*(F(i==j) for j in range(dim)))==0


def rate_certificates():
    def low(P,x,g,u,delta,L,K):
        margins=[delta+u-BASE,L-u-g,K,K-L+P+delta-10,
                 BUDGET-34-3*delta-L-u-K-2*x]
        return sum(a*b for a,b in zip((5,3,1,1,2),margins))-(P-F(5,2)-4*x-3*g)
    affine_identity(7,low)
    for x,g in product(map(F,("0",".01",".5","1")),repeat=2):
        delta=BASE-g-2*x
        u=BASE-delta
        L=g+u
        P=10-delta+L
        assert P==F(5,2)+4*x+3*g and 3*delta+L+u+2*x==F(45,2)
        assert 54-L>=37 and x+u<=P
    affine_identity(4,lambda g,l,j,t: (F(45,2)-g-3*l-j)+(j-g-l-t+17)
                    +4*(l-F(15,4))-(F(49,2)-2*g-t))
    affine_identity(3,lambda g,l,j: (F(45,2)-g-3*l-j)+j
                    +3*(l-F(15,4))-(F(45,4)-g))
    affine_identity(8,lambda noise,main,high,q,d,e,h,s:
                    noise+main+high+q-s-(d+e+h+q)
                    -(noise-s-e+main-d+high-h))
    print("scalar dual weights 5 3 1 1 2, cliff 5/2+4x+3g")
    print("independent digits g<=45/4, 2g+tau<=49/2, measure deficit>=59/2")
    print("joint normalized entropy<=93/2, gap>=15/2")

    def scalar_point(label,x,g,P,delta,u,rank=F(0)):
        L=g+u
        s=54-L
        assert s>=37 and 64-delta-s<=P and x+u<=64-delta-s
        build=64-delta-u
        lookup=34+3*delta+L+u+max(0,2*x-rank)
        assert max(build,lookup)<BUDGET
        print(label, "build", build, "candidates", lookup, "deficit", P-x-g)
    scalar_point("scalar",1,1,10,F(43,10),F(13,4))
    scalar_point("rank-conditioned",2,F(1,2),F(17,4),F(69,10),F(5,8),4)

    g,l,tau=F(56,5),F(94,25),F(2)
    L=g+l
    j=max(0,10+tau+L-27)
    build,visit=64-2*l,34+L+j+2*l
    assert max(build,visit)<BUDGET and L<=27-tau
    print("free upper tail", "build",build,"candidates",visit,"measure deficit",54-2*g-tau)

    g,delta,l,q=map(F,("14.31",".7","3.41","3.34"))
    D,E,H=g+q,24+delta-l+q,delta-l+q
    j=max(0,10-delta+g+l-27)
    build,visit=64-2*l-delta,34+g+l+j+2*delta+q
    assert q<l and max(build,visit)<BUDGET
    assert q+D+E+H==F(185,4)
    print("four-coefficient tilt", "build",build,"candidates",visit,"entropy",q+D+E+H)
    g,delta,l,q=map(F,("14.31","1.8","4.525","3.32"))
    D,E,H=g+q,24+delta-l+q,delta-l+q
    j=max(0,10-delta+g+l-27)
    build,visit=64-2*l-delta+q,34+g+l+j+2*delta
    assert max(build,visit)<BUDGET and l-q>1
    print("indexed sum at nullity >= 2q", "build",build,"candidates",visit,"entropy",q+D+E+H)
    affine_identity(4,lambda l,g,q,delta:
                    (F(45,2)-g-l-2*delta)+2*(2*l+delta-q-BASE)
                    -(3*l-g-2*q+BASE))
    affine_identity(4,lambda l,g,q,delta:
                    (F(45,2)-g-l-(g+l-17-delta)-2*delta)
                    +(2*l+delta-q-BASE)-(32-2*g-q))
    for indexed in (False,True):
        ell=F(8) if indexed else F(20,3)
        build=64-2*ell+2*int(indexed)
        visit=34+8+ell+2*int(not indexed)
        assert 10+8+ell<=27 and build==visit==(50 if indexed else F(152,3))
    print("two dyadic remainders, arbitrary M, geometric 152/3, augmented quotient 50")
    # Approach the supremum with a positive quotient exponent and positive strict time slack.
    for k in (100,1000,10000):
        e=F(1,k)
        g,delta,l,q=F("14.3")+e,F(".7"),F("3.4")+e,F("3.4")-6*e
        j=max(0,10-delta+g+l-27)
        entropy=q+(g+q)+(24+delta-l+q)+(delta-l+q)
        assert max(64-2*l-delta,34+g+l+j+2*delta+q)<BUDGET
        assert entropy==F("46.5")-25*e and l-q==7*e

    g,l,x,z=F(18),F("3.8"),F(".2"),F(".5")
    j=max(0,10+g+l-27)
    noise=max(34,10+9+l-x,27+3*z+j-x)
    build,visit=64-2*l,noise+g+l+2*x
    assert max(build,visit)<BUDGET
    print("growing spill denominator", "build",build,"candidates",visit,"height",g)
    i=F(".25")
    noise=max(34,10+2*i+g+l,27+j)
    visit=noise+g+l+i
    assert max(build,visit)<BUDGET
    print("two independent upper pivots", "build",build,"candidates",visit,"height",g)
    for t in (2,4,8):
        b=27*t
        B=1<<b
        for k in range(1,(1<<max(1,t//2))+1,2):
            v=1<<(9*t);r=v*v-v*k+k*k;z=v+k
            den=(1<<max(1,t//5))+1
            I=(-z-B*k**3)*pow(den,-1,1<<(64*t))
            assert z*r==B+k**3 and (I*(den*B*r-den)-z)%(B*B)==0
    for b in range(5,32):
        B=1<<b;v=1<<(b//3);c=1<<(b%3);k=3;den=5
        r=v*v-v*k+k*k;z=v+k
        I=(-z-c*B*k**3)*pow(den,-1,B*B)
        assert (I*(c*den*B*r-den)-z)%(B*B)==0

    x=g=F(".2")
    x1=F(".1")
    P,delta,u,g1=map(F,("2.4","6.55","1","4.75"))
    s,L=64-delta-P,g+u
    assert s>=54 and max(x+u,L)<=P and s-27+g1+L-x1<=34
    build,visit=64-delta-u,34+3*delta+L+u+2*x+x1
    assert max(build,visit)<BUDGET
    print("two scalar certificates", "build",build,"candidates",visit,"K2 deficit",P-x-g)
    for rho in (F(1,8),F(1,64),F(1,1024)):
        P,u,delta,g1=14*rho,5*rho,BASE-5*rho+rho/6,F("4.5")+rho
        s,L=64-delta-P,6*rho
        assert s>=54 and max(L,rho+u)<=P and s-27+g1+L-rho<=34
        assert 64-delta-u==BUDGET-rho/6
        assert 34+3*delta+L+u+3*rho==BUDGET-rho/2
        assert P-2*rho==12*rho and 27+P-rho-g1==F("22.5")+12*rho


def finite_geometry():
    sides=asym=0
    for n in (12,16,20):
        b=(27*n+32)//64
        for delta in range(n-2*b+1):
            available=b-delta
            top=band(n-delta,delta)
            lowmask=mask(n-b)
            rawsets=[i<<(n-b) for i in range(1<<available)]
            for v in rawsets:
                actual=closure(v|top,b)&lowmask
                assert actual.bit_count()==2*delta+v.bit_count()+(v>>(2*b)).bit_count()
                sides+=1
            for l,r in product(rawsets,repeat=2):
                joint=(closure(l|top,b)|closure(r|top,b))&lowmask
                assert joint.bit_count()==2*delta+(l|r).bit_count()+((l|r)>>(2*b)).bit_count()
                asym+=1
    print("scalar mask sides",sides,"asymmetric pairs",asym)


def carry_census():
    count=0
    for p in (4,5,6):
        M=1<<p
        for raw in range(1,M):
            sites=list(runs(raw))
            for d,A in product((1,3,5),(-5,1,3)):
                J=A*pow(d,-1,M)%M
                bands=[];pre=0
                for s,w in sites:
                    L=min(p-s,(max(1,abs(A)*(mask(w)//d))-1).bit_length())
                    if pre&band(s,L) or (bands and s<bands[-1][0]+bands[-1][2]):
                        break
                    pre|=band(s,L);bands.append((s,w,L))
                else:
                    digits=list(product(*[range(1<<w) for _,w in sites]))
                    messages=list(product(*[range(min(d,1<<w)) for _,w in sites]))
                    for base in range(M):
                        true=set()
                        for t in digits:
                            v=sum(u<<s for u,(s,w) in zip(t,sites))
                            true.add((tuple(u%d for u in t),((base+J*v)%M)&~pre))
                        guess=set()
                        for m in messages:
                            start=(base+J*sum(i<<s for i,(s,w) in zip(m,sites)))%M
                            states={start}
                            for i,(s,w,L) in zip(m,bands):
                                end=(mask(w)-i)//d
                                states={((z+(c<<(s+L)))%M) for z in states
                                        for c in (0,(((z>>s)&mask(L))+A*end)//(1<<L))}
                            guess.update((m,z&~pre) for z in states)
                        assert guess==true
                        count+=1
    print("exact local carry projections",count)


def measure():
    P,x,g=12,5,5
    M=1<<P
    pairs=[(d,r) for d in range(1,1<<x,2) for r in range(1,1<<g,2) if gcd(d,r)==1]
    assert len({r*pow(d,-1,M)%M for d,r in pairs})==len(pairs)
    b,tau,g=7,2,3
    vals={a+(c<<b)+(u<<(2*b-tau)) for a in range(1,1<<g,2)
          for c in range(1<<g) for u in range(1<<tau)}
    assert len(vals)==1<<(2*g+tau-1)
    B=1<<7;Q,D,r=3,5,9
    pairs2={e*pow(B*(Q*r-h)-D,-1,B*B)%(B*B)
            for e in range(1,64,2) for h in range(16)}
    assert len(pairs2)==32*16
    print("injective scalar reduced fractions",len(pairs),"low two-digit residues",len(vals),
          "distinct joint E,H choices",len(pairs2))


def controls():
    n=12;N=1<<n;K1=87;K2=5;G=0
    s=8;cap=10
    J=pow(K2,-1,N)
    spec=dict(n=n,kind="scalar",K1=K1,K2=K2,G=G,d=1,A=J%(1<<(cap-s)),
              sides=[dict(top=2,bands=[(s,2)])]*2)
    chart=compile_chart(spec)
    rows=[(1<<i,1<<i) for i in range(n)]
    assert list(map(int,chart.run("input",0,rows=rows).split()))==list(range(N))
    assert not chart.run("input",1,rows=rows).strip()
    spec["G"]=1003
    chart=compile_chart(spec)
    rows=[(1<<i,((1<<i)|1) if i%2 else (3<<i)&(N-1)) for i in range(n)]
    def f(u):
        y=((u^(u>>6))*K1)%N
        return ((y^(y>>5))*K2)%N
    def observation(u):
        l,r=f(u),f((u+spec["G"])%N)
        return sum(((((a&l).bit_count()+(b&r).bit_count())&1)<<i)
                   for i,(a,b) in enumerate(rows))
    t=observation(331)
    expected=[u for u in range(N) if observation(u)==t]
    assert list(map(int,chart.run("input",t,rows=rows).split()))==expected
    spec.pop("A")
    spec["scalar_search"]={"p":cap-s,"den":3,"residual":1}
    spec["first_scalar_search"]=dict(p=cap-s,denmin=3,den=5,residual=1,pivot="z0")
    request=json.dumps(dict(chart=spec,rows=rows,target=t))
    cli=subprocess.check_output([sys.executable,"-B",HERE/"bridge.py","/dev/stdin"],input=request,text=True)
    assert list(map(int,cli.split()))==expected
    B=1<<5;cap=11;s=1;A,C=3,5
    I=3*pow(B*(2*C-1)-3,-1,B*B)%(B*B)
    spec=dict(n=n,kind="limbs",K1=pow(I,-1,N),K2=pow(A+B*C,-1,N),G=G,
              digit_precision=10,sides=[dict(top=1,bands=[(s,2),(s+5,2)])]*2,
              tilt_search=[dict(pivot="u",qmin=2,qmax=2,main=3,high=1,residual=3)])
    hit=resolve(spec)["relations"][0]
    assert hit["into"]["high"]!=0
    assert list(map(int,compile_chart(spec).run("input",0,rows=[(1<<i,1<<i) for i in range(n)]).split()))==list(range(N))
    spec.pop("tilt_search")
    spec.update(index=6,index_v=12,relations=[dict(pivot="u",Q=6),dict(pivot="v",Q=12)])
    partial=compile_chart(spec).run("dense","plant").strip().split(",")
    assert int(partial[3])==6 and 0<int(partial[-1])
    whole=dict(n=18,kind="scalar",K1=87,K2=pow(225,-1,1<<18),G=0,d=1,A=1,
               sides=[dict(top=3,bands=[(10,4)])]*2)
    ranged=compile_chart(whole).run("shared","plant").strip().split(",")
    assert int(ranged[2])==7 and int(ranged[-1])==1<<18
    print("public row-mask controls",N,0,len(expected),"two scalar searches, nonzero H and composite moduli 6,12 passed")
    print("large range bucket, 128 equal-hole assignments, full seed list",ranged[-1])


def summary():
    from verify import METHODS
    rows=list(csv.DictReader((HERE/"verification.csv").open()))
    assert len(rows)==len(METHODS)*14
    for method in METHODS:
        assert sorted(int(r["n"]) for r in rows if r["method"]==method)==[*range(12,25),64]
    print("exact lists",len(rows),"reference points",sum(1<<int(r["left_bits"]) for r in rows),
          "empty lists",sum(r["solutions"]=="0" for r in rows),
          "solutions",sum(int(r["solutions"]) for r in rows))


if __name__=="__main__":
    rate_certificates()
    finite_geometry()
    carry_census()
    measure()
    controls()
    summary()
