"""Directed rational logarithms, mask-cover certificates and multiplier rates."""
from fractions import Fraction as Q
from math import comb, gcd, isqrt


def ln_unit(x,n=32):
    assert 1<=x<=2
    z=Q(x-1,x+1)
    v=sum((2*z**(2*j+1)/(2*j+1) for j in range(n)),Q())
    return v,v+2*z**(2*n+1)/((2*n+1)*(1-z*z))


LN2=ln_unit(Q(2))


def lg(x):
    x=Q(x)
    e=x.numerator.bit_length()-x.denominator.bit_length()
    if x<Q(2)**e:
        e-=1
    lo,hi=ln_unit(x/Q(2)**e)
    return e+lo/LN2[1],e+hi/LN2[0]


def entropy(x):
    a,b=lg(1/x)
    c,d=lg(1/(1-x))
    return x*a+(1-x)*c,x*b+(1-x)*d


def display(name, interval, places=8):
    scale=10**places
    lo,hi=interval
    def decimal(n):
        return f"{n//scale}.{n%scale:0{places}d}"
    print(name,decimal(lo*scale//1),decimal(-((-hi*scale)//1)))


def exponent(root,shift,den):
    scale=10**14
    v=isqrt(root*scale*scale)
    lo,hi=(Q(shift)+Q(v,scale))/den,(Q(shift)+Q(v+1,scale))/den
    return lg(lo)[0],lg(hi)[1]


def typical():
    p=Q(1,4)
    moments=[Q(1)]
    terms=32
    for j in range(1,terms+1):
        moments.append(p*sum(comb(j,i)*moments[i] for i in range(j))/(2**j-(1-p)))
    log_tail=Q()
    for j in range(1,terms+1):
        reflected=sum((-1)**i*comb(j,i)*moments[i] for i in range(j+1))
        assert 0<=reflected<=1
        log_tail += reflected/(j*2**j)
    tail=Q(1,(terms+1)*2**terms)
    lo,hi=1-(log_tail+tail)/LN2[0],1-log_tail/LN2[1]
    return 2*(1-p)+2*p*lo,2*(1-p)+2*p*hi


def mask_exponents():
    t=exponent(13,9,4)
    triple=exponent(130,18,8)
    assert Q("1.655987")<t[0]<t[1]<Q("1.655988")
    assert Q("1.877830")<triple[0]<triple[1]<Q("1.877831")
    display("mean two-digit exponent",t)
    display("typical iid two-digit exponent",typical())
    display("mean three-digit exponent",triple)
    display("two-digit saving at k=7.5T",(Q("7.5")*(2-t[1]),Q("7.5")*(2-t[0])))
    display("energy premise threshold",(Q("22.5")/(1+t[1]),Q("22.5")/(1+t[0])))


def cover():
    # q* solves -log2(q)=2q/(1-q). Monotonicity fixes the side of each endpoint.
    lo,hi=Q("0.3987543986025"),Q("0.3987543986026")
    assert lg(1/lo)[0]>2*lo/(1-lo) and lg(1/hi)[1]<2*hi/(1-hi)
    g=(1/hi-2,1/lo-2)
    display("sharp candidate-saving / unary-cost ratio",g)
    display("balanced time loss / unary cost",((3-g[1])/4,(3-g[0])/4))

    # An explicit rational upper certificate and two positive-rate ideal covers.
    q=Q(319,800)
    assert 319**481*2**638<800**481
    assert Q(162,319)<Q("0.50784")
    u=1-q
    bias=Q(1,100)
    frac=Q(36068479,10**12)
    def score(x):
        a,b=entropy((1+x)/2)
        return 1-b,1-a
    s0,s1=score(bias)
    j0,j1=[u*z for z in score(bias/u)]
    h0,h1=entropy(frac)
    e0,e1=entropy(frac/q)
    marker_L=h1-q*e0
    ball_L=j1-s0
    total_L=max(marker_L,ball_L)
    total_D=min(2*frac-marker_L,2*s0-j1)
    assert total_D>Q("0.5077")*total_L>0 and h0-q*e1>0 and j0-s1>0
    print("explicit ideal cover, D/L > 5077/10000")

    # Independent finite check of the anti-noise dual at tau=1/4.
    k=3
    N=1<<k
    words=range(N)
    sites=lambda S,i: {x>>i&1 for x in words if S>>x&1}
    profiles={s:[sites(s,i) for i in range(k)] for s in range(1,1<<N)}
    vals=[[3**(k-(x^y).bit_count())*5**(x^y).bit_count() for y in words] for x in words]
    for A,pa in profiles.items():
        col=[sum(vals[x][y] for x in words if A>>x&1) for y in words]
        mass=[0]*(1<<N)
        for B,pb in profiles.items():
            z=B&-B
            mass[B]=mass[B-z]+col[z.bit_length()-1]
            r=sum(len(a)==1 and a==b for a,b in zip(pa,pb))
            assert mass[B]**5*2**(3*r)*N**8 <= 16**(5*k)*(A.bit_count()*B.bit_count())**4
    print("anti-noise dual rectangles",len(profiles)**2)


def charts():
    q=Q
    # All positions and heights below are in units of T.
    u,g,x,t,s = map(q,(".1015",".0003",".0001",".104","53.6901"))
    k=q("7.5")-2*u+q(".025")
    low,gap,mid=map(q,(".00015",".00005",".0001"))
    assert low+gap+mid==g and low>x and g+x<t
    p=64-k-s
    assert s+2*t+u+g<54 and s>=37 and t>g+u and t+g+x<p
    deficit=p-(low+mid+g+x)
    first=64-k-2*u
    second=34+3*k+5*u+3*g+4*x
    assert (deficit,first,second)==tuple(map(q,("2.98725","56.475","56.4748")))
    assert p < q("2.5")+7*q(".025")+4*x+3*(t+g)
    print("two aligned raw bands",deficit,first,second)

    for lam in (q(1),q(1,5)):
        u,x,g,step=[lam*q(v) for v in (".038",".0004",".0036",".042")]
        low=lam*q(".0008")
        gstep=lam*q(".0014")
        k=q("7.5")-lam*q(".089")
        s=54-lam*q(".125")
        p=64-k-s
        assert low>x and 2*gstep+low==g and gstep>low
        assert s>=37 and step>u+g and step>u+x and g+x<p
        end=s+2*step+g+u
        high=end-54
        assert 0<high<g+u and s+step+u+g<54 and end<64-k
        first=64-k-3*u
        second=34+3*k+3*u+3*(u+g)+high+6*x
        deficit=p-3*low-x
        assert deficit==q("2.5")+lam*q(".2112")
        assert first==q("56.5")-lam*q(".025") and second==q("56.5")-lam*q(".0252")
        print("three crossing raw bands",lam,deficit,first,second)

    # Coefficients are ordered as 1,k,U,P,H,X,eta,L,D.
    build=[-q("7.5"),1,1,0,0,0,-1,-1,0]
    candidates=[q("22.5"),-3,-1,-1,-1,-1,-1,0,1]
    injection=[0,0,-1,1,0,0,0,0,0]
    assert [2*b+c+i for b,c,i in zip(build,candidates,injection)]==[q("7.5"),-1,0,0,-1,-1,-3,-2,1]
    for kind in ("aligned","compact"):
        seen=set()
        for den in range(1,16,2):
            for low in range(1,32,2):
                for mid in range(4):
                    A=low+(mid<<6)
                    for high in range(1,8):
                        R=A+(high<<12)
                        if gcd(den,A if kind=="aligned" else R)>1:
                            continue
                        key=R*pow(den,-1,1<<22) % (1<<22)
                        assert key not in seen
                        seen.add(key)
        print(kind,"distinct primitive residue descriptions",len(seen))


if __name__=="__main__":
    mask_exponents()
    cover()
    charts()
