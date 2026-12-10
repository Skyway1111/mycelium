"""Exact rate arithmetic, primitive-slope collision controls and public answer-list controls."""
import json
import subprocess
import sys
from fractions import Fraction as F
from math import gcd
from charts import HERE, center, compile_sparse, discover_digits, mask, run, smooth_factors
from verify20 import METHODS, make


def rates():
    target=F(113,2)
    k,u,x,g0,g1,gap,t=map(F,("6.55","1",".1","5.4",".35",".2","13"))
    s=37-k
    build=64-k-u
    candidates=34+3*k+2*u+g1+2*x
    assert g0+u<k and 37<s+t and s+t+g1+u<54
    assert x+g0<t and x+g1+t<27
    density=27-(g0-gap+g1+x)
    assert (build,candidates,density)==(F("56.45"),F("56.2"),F("21.35"))
    print("three independent digits and odd denominator",build,candidates,density)
    for eps in map(F,(".25",".01",".0001")):
        u,x,g1,gap=eps,eps/10,eps/3,eps/10
        k,g0=F("7.5")-19*eps/20,F("7.5")-2*eps
        assert 64-k-u<target and 34+3*k+2*u+g1+2*x<target
        assert 27-(g0-gap+g1+x)==F("19.5")+5*eps/3
        k=F("7.5")+eps
        x=F("7.5")-3*eps
        assert 34+2*k+x==64-k==target-eps
        assert 54-(24+3*x)==F("7.5")+9*eps and 4*x-30<0
    for x in map(F,("0",".1",".25")):
        L=15-4*x
        s=12+4*x
        assert s+L==27 and 34+L+F("7.5")+4*x==target
        assert x+2*(L-F("3.75"))+s==F("34.5")-3*x
    print("shifted two-digit denominator full entropy", "34.5-3x")
    print("first-inverse limiting distinct-residue entropy",F("46.5"),"deficit",F("7.5"))
    s,L,g,ell,q,main,high,W,visible=map(F,("11","15.8","12","3.8","3.65","16","2","43.5","9"))
    quotient=ell-q
    determinant=64-s
    entropy=q+main-quotient+high-quotient+W-s-quotient
    assert s+L<=27 and g+ell==L and q<ell and visible<=s and main>=L
    assert W+main+high+q-visible==F("56.15") and 64-2*ell==F("56.4")
    assert entropy==F("53.7") and determinant==53
    print("shifted joint zero-lane determinant, entropy, build, candidates", determinant,entropy,64-2*ell,W+main+high+q-visible)
    qlo,d,H,E=map(F,("3.55","15.85","1.85","31.7"))
    assert q+d+H+E-determinant==F(".05") and qlo+d+H+E-determinant==-F(".05")
    z=ell-qlo
    worst=(s+E+z)+(d+z)+(H+z)+q-visible
    assert worst==F("55.8")
    print("pivot almost surely long: surplus, bad fraction exponent, candidates",F(".05"),-F(".05"),worst)
    for b0 in range(3,8):
        B0=1<<b0
        for C0 in range(1,B0):
            for D0 in (1,2,3,7):
                hits=sum(abs(center(v*C0,B0))<=D0 for v in range(1,B0,2))
                assert hits<=2*D0
    m,degree=16,5
    g=27*(1-F(degree,m))
    ell,x,eta=map(F,("3.8",".05",".05"))
    spill=g+ell-17
    assert 10+27-g+ell-x<34 and 27+m*eta+spill-x<34
    assert 34+g+ell+2*x==F("56.4625")
    print("dyadic-factor height and time",g,max(64-2*ell,34+g+ell+2*x))
    for bits in (6,27,127,257,3371):
        z,r=smooth_factors(bits,m,degree,1)
        B=1<<bits
        for d in (1,3,7):
            I=(-z+B)*pow(d,-1,B*B)%(B*B)
            assert (I*(d*B*r-d)-z)%(B*B)==0
    rho,u,k,P=map(F,(".5","1.1","6.425","1.7"))
    x=g=x1=rho
    L=u+g
    s=64-k-P
    e0,e1=map(F,("4","2"))
    assert s>=54 and L<P and x+u<P and L>x1
    assert s-54+(27+P+e1)+L-x1<=34 and s-27+e0+L-x1<=34
    assert L-x1==u
    build,candidates=64-k-u,34+3*k+u+2*x+2*x1
    assert max(build,candidates)<target
    print("two successive copies, P, deficit, build, candidates",P,P-x-g,build,candidates)
    for rho in map(F,(".1",".5","1")):
        eta=rho/10
        u=2*rho+eta
        k=F("7.5")-u+eta/4
        P=3*rho+2*eta
        assert 64-k-P>=54 and 64-k-u<target and 34+3*k+u+4*rho<target
    for b,p in ((5,9),(7,12),(27,53)):
        B=1<<b
        I=3
        u,v=21,21+(1<<(p-b))
        D=5
        E=I*(B*u-D)%(1<<p)
        assert I*(B*v-D)%(1<<p)==E
        assert (I*(v-u))%(1<<(p-b))==0
    print("paired residual index at p=53,b=27",2*53-27)


def census():
    for b,X,K in ((9,8,3),(12,16,5),(14,16,6)):
        B=1<<b
        slopes=[(q,h) for q in range(X//2+1,X+1,2) for h in range(1,X//2+1) if gcd(q,h)==1]
        total=unique=bad=0
        for A in range(1,B,2):
            seen={}
            for q,h in slopes:
                for j in range(K):
                    C=(A*h-(A*q//B)+j)*pow(q,-1,B)%B
                    E=(A*q)%B+B*j
                    assert ((A+B*C)*(q-B*h)-E)%(B*B)==0
                    if C in seen:
                        q0,h0=seen[C]
                        delta=q*h0-q0*h
                        assert delta and abs(delta)<B and abs(center(A*delta,B))<=2*X*(1+K)
                        bad+=1
                    else:
                        seen[C]=(q,h)
                    total+=1
            unique+=len(seen)
        print("first-residue census",b,total,unique,bad)
    for width in (2,4,6,10):
        N=1<<width
        exits={(r-13*((r*pow(13,-1,N))%N))//N for r in (-25*x for x in range(N))}
        print("13w=-25x digit",width,"distinct exits",len(exits))
    checked=0
    for d,r in ((13,-25),(5,3),(3,7),(1,-9)):
        for incoming in range(-8,9):
            for w in (1,2):
                N=1<<w
                seen=set()
                for x in range(N):
                    y=((incoming+r*x)*pow(d,-1,N))%N
                    seen.add((incoming+r*x-d*y)//N)
                assert len(seen)==N
                checked+=1
            for width in (5,8):
                N=1<<width
                direct={(incoming+r*x-d*(((incoming+r*x)*pow(d,-1,N))%N))//N for x in range(N)}
                at=[set() for _ in range(width+1)]
                at[0].add(incoming)
                for pos,states in enumerate(at[:-1]):
                    for carry in states:
                        w=min(width-pos,1+((carry^pos)&1))
                        radix=1<<w
                        for x in range(radix):
                            y=((carry+r*x)*pow(d,-1,radix))%radix
                            at[pos+w].add((carry+r*x-d*y)//radix)
                assert at[-1]==direct
                checked+=1
    print("one/two-bit singleton buckets and adaptive exit comparisons",checked)
    for bits in range(1,8):
        B=1<<bits
        # Each two-zero-lane translation is a low-prefix XOR mask.
        for x in range(B):
            for y in range(B):
                for e in (0,1):
                    d=(x^y)^(x^((y+e)%B))
                    assert d&(d+1)==0


def controls():
    p=27
    J=(3+(5<<12))*pow(5,-1,1<<p)%(1<<p)
    d,terms=discover_digits(J,p,[0,12],[3,5],5)
    assert d==5 and terms==[(0,3),(12,5)]
    spec=make(12,"first")
    spec.pop("relations")
    spec["first_search"]={"max_q":7,"max_e":15}
    compile_sparse(spec)
    n=12
    rows=[(1<<j,1<<j) for j in range(n)]
    for method in ("three","denominator","first","double","joint-cover","cover","production-scalar"):
        spec=make(n,method)
        spec["G"]=0
        for target in (0,1):
            got=list(map(int,run(spec,"input",target,rows=rows).split()))
            want=list(range(1<<n)) if target==0 else []
            assert got==want
        print("public shared matrix full/empty",method,1<<n,0)
    for method in METHODS:
        query=dict(chart=make(n,method),rows=[(1<<i,0) for i in range(n)],target=0)
        output=subprocess.check_output([sys.executable,"-B",HERE/"charts.py","/dev/stdin"],
                                       input=json.dumps(query),text=True)
        assert output=="0\n"
    print("supplied JSON entry-point comparisons",len(METHODS))


if __name__=="__main__":
    rates();census();controls()
