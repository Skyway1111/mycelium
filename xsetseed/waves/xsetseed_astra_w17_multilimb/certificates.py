"""Exact finite checks for the window, mirror and palette bounds."""
from collections import Counter,defaultdict
from fractions import Fraction as F
from itertools import combinations,product
from math import gcd, isqrt
from random import Random

def mask(n):return (1<<n)-1

def runsword(n,p,z,num,den):
    raw=bytearray((n+7)//8)
    for i in range(n):
        if (i*z%p)*den<p*num:raw[i//8] |= 1<<(i%8)
    return int.from_bytes(raw,"little")

def character(n,exponents):
    # The first nonzero difference of two points in the same torus box suffices.
    p=max(2,isqrt(n)); budget=max(1,p//max(1,n.bit_length()**2))
    es=sorted(set(exponents)-{0});d=max(1,len(es))
    lo,hi=1,budget+1
    while lo+1<hi:
        m=(lo+hi)//2
        if m**(2*d)<=budget:lo=m
        else:hi=m
    seen={}
    for j in range(budget+1):
        key=tuple((j*e%p)*lo//p for e in es)
        if key in seen:
            z=j-seen[key];break
        seen[key]=j
    assert all(min(z*e%p,-z*e%p)*lo<=p for e in es)
    return p,z,lo

def phase(n,exponents,num,den):
    p,z,m=character(n,exponents)
    return p,z,m,runsword(n,p,z,num,den)

def phase_checks():
    count=0
    for n in (12,24,64,512,4096,65536):
        a=(30*n+32)//64;b=(27*n+32)//64
        for num,den in ((1,2),(a*n, n*(2*n+n-2*b))):
            es=[a,b,n//3,n-2];p,z,scale,S=phase(n,es,num,den)
            p0=p//gcd(p,z)
            err=n//p0+p0+2
            assert abs(S.bit_count()*den-n*num)<=den*err
            # Exact boundary coverage at finite precision, with circular endpoints.
            for e in es:
                dist=min(z*e%p,(-z*e)%p)
                for i in range(n-e):
                    if ((S>>i)^(S>>(i+e)))&1:
                        t=i*z%p
                        assert min(t,p-t)*den<=dist*den or min(abs(t*den-p*num),p*den-abs(t*den-p*num))<=dist*den
                    count+=1
    for n in (1<<36,1<<40):
        p,z,m=character(n,[30*n//64,27*n//64,n//5])
        assert m>=2 and z>0
        count+=1
    return count

def rank(rows):
    p={}
    for v in rows:
        while v:
            k=v.bit_length()-1
            if k not in p:p[k]=v;break
            v^=p[k]
    return len(p)

def gaussian(n,k):
    if not 0<=k<=n:return 0
    z=F(1)
    for i in range(k):z*=F((1<<(n-i))-1,(1<<(k-i))-1)
    assert z.denominator==1
    return int(z)

def intersection_counts():
    total=0
    for n in range(1,8):
        for k in range(n+1):
            hist=[Counter() for _ in range(n+1)]
            for piv in combinations(range(n),k):
                free=[(j,i) for j,p in enumerate(piv) for i in range(p+1,n) if i not in piv]
                for pat in range(1<<len(free)):
                    rows=[1<<p for p in piv]
                    for idx,(j,i) in enumerate(free):rows[j]|=((pat>>idx)&1)<<i
                    for p in range(n+1):
                        d=k-rank([x>>p for x in rows]);hist[p][d]+=1
                    total+=1
            for p,h in enumerate(hist):
                for j in range(min(p,k)+1):
                    should=gaussian(p,j)*gaussian(n-p,k-j)*(1<<((p-j)*(k-j)))
                    assert h[j]==should
                assert sum(h.values())==gaussian(n,k)
    return total

def hardtags():
    count=0
    for d,pl,ph in product(range(5),repeat=3):
        p=max(pl,ph);t=max(p,d)
        # Independently generated physical radix-four blocks.
        def digits(width):
            G=sum(1<<i for i in range(0,width,2))
            vals=set()
            for u in range(1<<width):
                for h in range(1<<width):
                    if h & (G<<1):continue
                    vals.add((u^h,(u^(h+G))&mask(width)))
            return vals
        raw=set()
        for (ll,lh),(hl,hh) in product(digits(t),digits(p)):
            raw.add((ll&mask(d),lh&mask(d),(ll^hl)&mask(pl),(lh^hh)&mask(ph)))
        assert len(raw)>=(1<<(d+d//2+max(pl,ph)+min(pl,ph)//2))
        count+=len(raw)
    return count

def rankcost():
    cuts=0
    for T in (1,2,3,4):
        for i,j in product(range(27*T+1),repeat=2):
            y=max(i,j);v=min(y,10*T)
            for d in range(max(0,10*T-y)+1):
                m=min(3*T,max(0,10*T-y))
                for pl,ph in product(range(m+1),repeat=2):
                    ei,ej=pl+d,ph+d
                    deficit=F(min(ei,ej),2)
                    # Private rank for the priced ideal generic dimensions.
                    fan=min(ei,j,ei-deficit)
                    post=max(64*T-i,64*T-j+fan)
                    coarse=64*T+min(0,-30*T+2*y+v)-deficit
                    assert max(post,coarse)>=F(113*T,2)
                    cuts+=1
    return cuts

def mirror_finite():
    total=0
    for n in range(6,11):
        P=1<<n;b=(27*n+32)//64
        for h in range(1,n//2+1):
            for q in range((1<<(h-1))|1,1<<h,2):
                for k,l in product(range(b+1),repeat=2):
                    # Independent multiplicity per middle bin, computed pointwise.
                    bins=[set() for _ in range(P>>l)]
                    for w in range(P): bins[w>>l].add(((q*w)%P)>>k)
                    nominal=max(F(1),min(F(1<<l),F(q*(1<<l),1<<k)))
                    if q*(1<<l)>P//2:continue
                    assert min(map(len,bins))>=nominal/2
                    assert max(map(len,bins))<=3*nominal
                    total+=len(bins)
    return total

def mirror_leaves():
    total=0
    for n in (8,9,10):
        P=1<<n;a=(30*n+32)//64;b=(27*n+32)//64;W=2*mask(n-a)
        I=1+(1<<(n-a+3))
        for q in (3,5,7):
            for k1,l1,k2,l2 in ((2,1,3,2),(3,2,1,1),(3,1,2,2)):
                A=[]; neighborhoods=[]
                for k,l in ((k1,l1),(k2,l2)):
                    bins=[set() for _ in range(P>>l)]
                    J=pow(q,-1,P)
                    for x in range(P):
                        w=J*x%P;y=w^(w>>b)^(w>>(2*b))
                        bins[y>>l].add(x>>k)
                    byraw=[[] for _ in range(P>>k)]
                    for j,links in enumerate(bins):
                        for c in links:byraw[c].append(j)
                    A.append(bins);neighborhoods.append(byraw)
                t=23%P
                offs={((I*(z1-z2)+v+t)%P) for z1 in range(1<<l1) for z2 in range(1<<l2) for v in range(-W,W+1)}
                def hit(j,k):return (I*((k<<l2)-(j<<l1)))%P in offs
                weighted=sum(len(x)*len(y) for i,x in enumerate(A[0]) for j,y in enumerate(A[1]) if hit(i,j))
                brute=sum(hit(i,j) for ax in neighborhoods[0] for ay in neighborhoods[1] for i in ax for j in ay)
                assert weighted==brute
                total+=brute
    return total

def mirror_rates():
    count=0
    for T in (1,2,3,5,16):
        heights=range(1,32*T+1) if T<=5 else (1,7*T,15*T//2,14*T,15*T,16*T,24*T,32*T)
        for h in heights:
            # Symmetrizing to the better saving and smaller error on both sides is a lower bound.
            opt=64*T
            for k,l in product(range(27*T+1),repeat=2):
                f=min(k,max(h,k-l))
                val=max(64*T-k+f,34*T+l+2*f)
                opt=min(opt,val);count+=1
            assert opt==min(64*T,49*T+h)
        # Explicit disjoint noise arcs and exact valuation-grid counts at native or growing n.
        n=64*T;a=30*T;W=2*mask(n-a);I=1+(1<<(n-a+3))
        for ll,lh in ((1,7*T),(7*T,8*T),(8*T,8*T),(14*T,16*T)):
            u=1<<min(ll,lh);m=1<<max(ll,lh)
            assert I>2*W and I*(m-1)+2*W<1<<n
            for j in {0,1,m//2,m-1}:
                cnt=(I*j+W)//u-(I*j-W-1)//u
                assert abs(cnt*u-(2*W+1))<=u
    return count

def palette():
    # Keep physical raw-coset labels and form their two difference pools separately.
    total=0
    for n,g,l,d in ((18,5,1,1),(24,7,1,1),(32,9,2,1),(64,15,3,1)):
        b=(27*n+32)//64;p=n-2*b-d;B=1<<b;P=1<<n;m=1<<(n-d);R=(1<<(g-1))+3
        J=R*(1+B);K=pow(J,-1,P);L=l+g;j=max(0,p+L-b)
        S=(mask(l)<<p)|(mask(l)<<(p+b))|(mask(d)<<(p+2*b))
        def lift(w):return (w^(w>>b)^(w>>(2*b)))%m
        C=4; pools=[set() for _ in range(C)];upper=[set() for _ in range(C)]
        w0=(mask(L)-R)//2
        for tag in range(1<<j):
            t=next(v for v in range(0,1<<p,3) if v&mask(j)==tag)
            # At native width use an explicit stride through the true physical union.
            for v in range(0,1<<L, 83 if n==64 else 1):
                w=t|(w0<<p)|(v<<(p+b));ww=w+(R<<p)
                x=w*K%P;xx=ww*K%P
                if (x^xx)&(mask(n)^S):continue
                label=x&~S
                pools[((label*0x9e37)^(label>>b)).bit_count()%C].add((lift(ww)-lift(w))%m)
        for v,t in product(range(1<<l),range(1<<d)):
            w=(R*v<<(p+b))|(t<<(p+2*b));assert not ((K*w%P)&~S)
            upper[0].add(lift(w))
        mixed=[{(v+w)%m for v in a for w in b0} for a,b0 in product(pools,upper)]
        union=set().union(*mixed);assert union
        assert max(map(len,mixed))*C*C>=len(union)
        assert union=={(v+w)%m for v in set().union(*pools) for w in set().union(*upper)}
        total+=len(union)
    return total

def top_copies():
    total=0
    for n in [*range(12,25),64]:
        b=(27*n+32)//64;h=n-2*b;delta=min(h,(15*n+127)//128);p=h-delta
        P=1<<n;B=1<<b;M=mask(delta);mod=1<<(n-delta)
        J=((1<<max(3,(143*n+639)//640-1))+3)*(1+B)
        K=pow(J,-1,P);seen=set()
        for lo,up in product(range(1<<delta),repeat=2):
            w=((lo^up)<<p)|(up<<(p+b));other=w|(M<<(p+2*b))
            assert ((K*w)^(K*other))%mod==0
            y=w^(w>>b)^(w>>(2*b));z=other^(other>>b)^(other>>(2*b))
            v=(z-y)%mod
            assert v==(((M-2*lo)<<p)+((M-2*up)<<(p+b)))%mod
            seen.add(v)
        assert len(seen)==1<<(2*delta)
        total+=len(seen)
    return total

def noise_layers():
    total=0
    for k in range(3,11):
        m=1<<k
        for w in range(1,m//4+1):
            for v in range(k):
                scaled=((i<<v)%m for i in range(1,m,2))
                count=sum(min(x,(-x)%m)<=2*w for x in scaled)
                assert count<=4*w
                total+=1
    return total

def naf(x,n):
    used=0
    for i in range(n):
        if x&1:
            d=2-(x&3);x-=d;used+=1
        x>>=1
    return used

def dense():
    total=0
    for n in [*range(12,25),64,128,256,1024]:
        P=1<<n
        for p,q in ((3,5),(5,7),(3-(1<<(n//2)),5+(1<<(n-2)))):
            for a,b in ((p,q),(q,p)):
                v=a*pow(b,-1,P)%P
                m=n//2 if abs(a)>7 or abs(b)>7 else n
                z=v&mask(m);tr=((z^(z>>1))&mask(m-1)).bit_count()
                assert 2*naf(z,m)>=tr and tr>=m//4-2
                total+=1
    return total

def parity_cut():
    checked=0
    for n in [*range(12,25),64,128,256,512,1024]:
        P=1<<n;b=(27*n+32)//64;a=(30*n+32)//64
        for num,den in ((3,13),(13,3)):
            taps=([(6*j,-((-1)**j)) for j in range(n//6+1)] +
                  [(6*j+4,(-1)**j) for j in range(n//6+1)]) if den==13 else [(0,-1)]+[(i,-1) for i in range(4,n,2)]
            taps=sorted((e,v) for e,v in taps if e<n)
            unit=num*pow(den,-1,P)%P
            assert sum(v<<e for e,v in taps)%P==unit
            x=unit;sites=[]
            for i in range(n):
                if x&1:
                    sites.append(i);x-=2-(x&3)
                x>>=1
            assert sites==[e for e,v in taps] and all((e%2)==0 for e in sites)
            for e in sites:
                assert all((i%2)==((i+e)%2) for i in range(n-e))
                checked+=n-e
            if n%128==0:assert a%2==b%2==0
    return checked

if __name__=='__main__':
    print('check,count',flush=True)
    for f in (phase_checks,intersection_counts,hardtags,rankcost,mirror_finite,mirror_leaves,mirror_rates,palette,top_copies,noise_layers,dense,parity_cut):
        print(f.__name__,f(),sep=',',flush=True)
