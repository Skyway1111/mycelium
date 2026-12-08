"""Finite exact hull, norm, exponent, and projected-difference certificates."""
from fractions import Fraction as F
from itertools import product
from random import Random
import sys
import numpy as np
from hulls import band, chain_instance, gray, hull, lin, mix, shifts, translation
from solvers import cut_windows
from packed import Digits, support, unit_support
from audit import domain, forward

H=[[[8,0],[16,1]],[[16,1],[8,2]],[[8,2],[16,4]],[[16,4],[4,4]],
   [[4,4],[4,16]],[[4,16],[2,8]],[[2,8],[1,16]],[[1,16],[0,8]]]


def plus(a,b):
    return tuple(x+y for x,y in zip(a,b))


def times(a,b):
    c=[0]*5
    for i,x in enumerate(a):
        for j,y in enumerate(b):
            c[i+j]+=x*y
    return (c[0]+2*c[3],c[1]+2*c[4],c[2])


def sign(v):
    if not any(v): return 0
    lo,hi=F(1259,1000),F(1260,1000)
    assert lo**3<2<hi**3
    while True:
        lower=sum(c*(lo if c>0 else hi)**i for i,c in enumerate(v))
        upper=sum(c*(hi if c>0 else lo)**i for i,c in enumerate(v))
        if lower>0:return 1
        if upper<0:return -1
        m=(lo+hi)/2
        if m**3<2: lo=m
        else: hi=m


def minus(a,b):
    return plus(a,tuple(-c for c in b))


def local():
    nsets=0
    for d,i,o in product(range(8),range(2),range(2)):
        words=[x|(((x+d+i)%8)<<3) for x in range(8) if (x+d+i)//8==o]
        shape=hull(d,i,o)
        actual=0 if shape is None else 1<<len(shape[1])
        assert actual==H[d][i][o]
        if words:
            base,dirs=shape
            support={base^v for _,v in gray(dirs)}
            assert set(words)<=support and len(support)==actual
            for mask in range(64):
                if len({(v&mask).bit_count()%2 for v in words})==1:
                    assert len({(v&mask).bit_count()%2 for v in support})==1
        nsets+=1
    zero=(0,0,0);one=(1,0,0)
    for cube in (False,True):
        u=(0,1,0) if cube else (2,0,0)
        powers=[one]
        for _ in range(4):
            powers.append(times(powers[-1],u))
        lam=plus(powers[4],u)
        def norm(v):
            x,y=v
            if sign(minus(x,y))<0:x,y=y,x
            return plus(times(u,x),y)
        def update(state,d):
            M=[[powers[h.bit_length()-1] if h else zero for h in row] for row in H[d]]
            return tuple(plus(times(state[0],M[0][j]),times(state[1],M[1][j])) for j in (0,1))
        for v in ((zero,one),(one,zero),(one,one)):
            for d in range(8):
                assert sign(minus(times(lam,norm(v)),norm(update(v,d))))>=0
        v=(one,zero)
        for d in [5,2]*40:
            nxt=update(v,d)
            assert sign(minus(times(lam,norm(v)),norm(nxt)))==0
            v=nxt
    print('digit hulls',nsets,'cone inequalities',48,'equality steps',160)


class I:
    def __init__(self,a,b=None):
        self.lo=F(a);self.hi=F(a if b is None else b)
    def __add__(self,other):
        if not isinstance(other,I): other=I(other)
        return I(self.lo+other.lo,self.hi+other.hi)
    __radd__=__add__
    def __neg__(self):return I(-self.hi,-self.lo)
    def __sub__(self,other):return self+(-other)
    def __rsub__(self,other):return other+(-self)
    def __mul__(self,other):
        if not isinstance(other,I):other=I(other)
        vals=[x*y for x,y in product((self.lo,self.hi),(other.lo,other.hi))]
        return I(min(vals),max(vals))
    __rmul__=__mul__
    def __truediv__(self,other):
        if not isinstance(other,I):other=I(other)
        assert other.lo*other.hi>0
        return self*I(1/other.hi,1/other.lo)
    def __rtruediv__(self,other):return I(other)/self
    def encloses(self,a,b):
        assert F(a)<self.lo<=self.hi<F(b),(a,float(self.lo),float(self.hi),b)


def rates():
    def logq(x):
        u=F(x-1,x+1)
        s=sum(2*u**j/j for j in range(1,140,2))
        return I(s,s+2*u**141/(141*(1-u*u)))
    log3=logq(3)/logq(2)
    gamma=F(5,3)-log3
    mu=2*log3-2
    alpha=mu/(3*(mu+gamma))
    alpha.encloses('.31157391553','.31157391554')
    scale=10**18
    lo,hi=scale,2*scale
    while hi>lo+1:
        mid=(hi+lo)//2
        if mid**128<scale**128*2**113:lo=mid
        else:hi=mid
    root=I(F(lo,scale),F(hi,scale))
    d=32*(1-1/(2*root-1));c=(d-20)/2
    eta=1/(3*(1+gamma))
    for e,fheight,lo,hi in [(I(0),64,'.46095608','.46095610'),(I(0),32,'.30906212','.30906214'),
                             (I('9.5'),64,'.54939036','.54939038'),(10-c,64,'.56497038','.56497040')]:
        s=e if e.lo>=7 else I(7)
        ph=(c if e.lo>=c.hi else e)+(e-7 if e.lo>=7 else I(0))
        A=27+c-s
        w=64-s if fheight==64 else A+32
        m=w-A
        E=w+m-64
        k=eta*(E-c)
        # The increasing leaf count and the decreasing cube-root term are equal.
        assert (m/3-k).lo>0 and (c+k-(E+c-m+mu*k)).lo>0
        ((ph+c+k)/d).encloses(lo,hi)
    threshold=(F(555,1000)*d+7-2*c-eta*(37-2*c))/(1-eta)
    threshold.encloses('9.66293442','9.66293444')
    (alpha*(64-2*d)/d).encloses('.36917802','.36917804')
    ((64+(F(555,1000)/alpha-1)*d)/2).encloses('39.84987','39.84989')
    ((F(555,1000)*d/alpha-(64-2*d))/2).encloses('5.99228','5.99230')
    (alpha*(64-2*d+10)/d).encloses('.52422894','.52422896')
    (F(555,1000)*d-(30-d)).encloses('1.24763','1.24764')
    ((30-d)/d).encloses('.49291299','.49291301')
    for t,lo,hi in [(F(555,1000),'4.15269','4.15270'),(F(638,1000),'5.82057','5.82058')]:
        (t*d-7).encloses(lo,hi)
    # Independent integer minimizations of all prefix/propagation cuts.
    checks=0
    for T in (1,2,3,5):
        n,a,b=64*T,30*T,27*T
        for r in range(n-a+1):
            expected=F(46*T) if r>=n-a else F(172*T-r,3) if r>=10*T else n-F(a+r,4)
            best=min(max(p,n-max(0,min(p-2*b,n-2*b))-2*max(0,p-(n-b)) + max(0,n-a-r))
                     for p in range(n-b, n+1))
            # Above 2b these disjoint-run expressions apply up through all competitive cuts.
            assert 0<=best-expected<=1
            checks+=1
        for R in range(8*T,34*T+1):
            g=F(a+R,5) if R<=20*T else F(20*T+R,4)
            best=min(max(p,n-z,n+n-a-R+z-(max(0,p-2*b)+2*(p-(n-b))))
                     for p in range(n-14*T,n-6*T+1) for z in range(R+1))
            assert 0<=best-(n-g)<=2
            checks+=1
    print('rational rate enclosures passed; integer cut optima',checks)


def spread():
    rng=Random(0x17a3)
    for n in [*range(12,25),64]:
        a,b=shifts(n);d=round(.313983468*n);L=n-a-b;p=b+d+1
        bits=min(a,n-a)-max(d,p-a)
        stripe=rng.getrandbits(bits)<<max(d,p-a)
        base=stripe|(stripe<<a)
        g=((1<<n)-(1<<d)-2*base)% (1<<n)
        K2=rng.getrandbits(n)|1
        qs=range(1,1<<(b-d),2) if n<64 else [1,3,7,15,31,63,127,85,109]
        verified=0;max_seen=0
        for q in qs:
            k1=q+(rng.getrandbits(n-p)<<p)
            seen=set()
            for u in domain(base,(1<<d)-1):
                x,_=forward(u,n,k1,K2);h,_=forward(u+np.uint64(g),n,k1,K2)
                seen.update(map(int,np.unique((h-x)&np.uint64((1<<(d+1))-1))))
            expect=1<<(min(d,L)+((q-1)% (1<<max(0,d-L))).bit_count())
            assert len(seen)==expect
            max_seen=max(max_seen,expect);verified+=1
        print(n,'spread',verified,verified<<d,max_seen,sep=',')
    for d in range(4,100):
        for L in range(d//3,d//2):
            for height in range(1,min(d-L,10)+1):
                w=max((q-1).bit_count() for q in range(1,1<<height,2))
                assert w==height-1
                for t in (F(555,1000),F(638,1000)):
                    assert (L+w>t*d)==(height>=int(t*d)-L+2)


def structural():
    rng=Random(1702)
    npoints=0;nhulls=0;npacks=0
    for n in [*range(12,25),64]:
        for _ in range(20):
            rows=rng.randint(3,10);L=rng.randint(0,min(2,n-5))
            w=rng.randint(3,min(9,n-L))
            D=rng.getrandbits(n-L)<<L
            labels=sorted({(rng.getrandbits(L),rng.getrandbits(n-w-L)) for _ in range(4)})
            l=[rng.getrandbits(rows) for _ in range(n)];h=[rng.getrandbits(rows) for _ in range(n)]
            target=rng.getrandbits(rows)
            ambient=[(hi<<(L+w))|(z<<L)|low for low,hi in labels for z in range(1<<w)]
            truth=sorted(x for x in ambient if lin(l,x)^lin(h,(x+D)% (1<<n))==target)
            assert sorted(translation(n,l,h,target,D,L,w,labels,rows,[0]*3))==truth
            npoints+=len(ambient);nhulls+=1
        a,b=shifts(n);p=round(56.5*n/64);r=min(a,n-a);gap=max(1,round(8*n/64))
        h=max(1,r-gap-1);R=r-h;z=max(1,R-1);L=h+z
        runs=cut_windows(n,p,n)
        group=Digits(runs);mask=(1<<n)-1
        for signs in product(range(2),repeat=2):
            g=rng.getrandbits(n)
            for lane,bit in zip((0,a),signs):
                g &= ~band(h+lane,r+lane)
                if bit:g |= band(h+lane,r+lane)
            k1=rng.getrandbits(n)|1
            for _ in range(128):
                u=rng.getrandbits(n)
                if any(((u>>(lane+h))% (1<<z))==(0 if bit else (1<<z)-1) for lane,bit in zip((0,a),signs)):
                    continue
                uh=(u+g)&mask
                va,vh=u^(u>>a),uh^(uh>>a)
                j=(vh% (1<<r))-(va% (1<<r))
                assert abs(j)<1<<L
                S=(g>>r)<<r
                raw=g+(vh-uh)-(va-u)
                q=(raw-S-j)//(1<<r)
                assert S+j+(q<<r)==raw and abs(q)<=((2*((1<<(n-a))-1)+(1<<r)-1)//(1<<r)+2)
                yl=k1*va&mask;yr=k1*vh&mask;center=k1*S&mask
                gapword=k1*(j+(q<<r))&mask
                ztag=int(group.project(np.uint64(gapword),True))
                for (lo,hi),off in zip(runs,group.offset):
                    m=1<<(hi-lo);v=((yr>>lo)-(yl>>lo)-(center>>lo)-(ztag>>int(off)))%m
                    assert min(v,m-v)<=(2 if lo else 0)
                npacks+=1
    symbolic=0
    for n in range(8,15):
        for trial in range(4):
            p=rng.randrange(n-4,n)
            runs=cut_windows(n,p,n)
            if not runs:continue
            gp=Digits(runs);r=rng.randrange(2,p);J=1<<rng.randrange(0,4);Q=rng.randrange(0,4)
            tags=np.arange(gp.size,dtype=np.uint64)
            for t in (1,2,5):
                _,bitmap=support(n,1,r,J,Q,t,gp,False)
                assert np.array_equal(bitmap(tags),unit_support(r,J,Q,t,gp)(tags))
                symbolic+=gp.size
    print('symbolic support memberships',symbolic)
    print('mixed box sections',nhulls,'points',npoints,'physical packing witnesses',npacks)


def root_barrier():
    checks=0
    for m in range(1,257):
        best=min(max(F(l,2),m-l-1) for l in range(m+1))
        assert F(m-1,3)<=best<=F(m,3)+1
        for pieces in (3,4):
            for l in range(pieces,min(m,12)+1):
                cuts=[l*i//pieces for i in range(pieces+1)]
                mid=cuts[pieces//2]
                # Each stream has the seam bit. Only records agreeing on it pair.
                a=list(range(1<<mid))
                b=list(range(1<<(l-mid+1)))
                assert len(a)*len(b)==2<<l
                if m==l:
                    words=[u|((v>>1)<<mid) for u in a for v in b if (u>>(mid-1))==(v&1)]
                    assert sorted(words)==list(range(1<<l))
                checks+=1
    print('raw root coverage and integer minimization',checks,256)


def sharp_hulls():
    cases=0;checked=0
    for n in [*range(12,25),64]:
        m=6+n%3
        j=n-m
        D=sum((5 if a%2==0 else 2)<<(3*a) for a in range((m+2)//3))% (1<<m)
        left=[1<<a for a in range(n)];right=[0]*n
        for k in range(m//3+1):
            states=[(0,0)]
            for a in range(k):
                g=(D>>(3*a))&7
                states=[(o,r+H[g][ci][o].bit_length()-1) for ci,r in states for o in (0,1)]
            mean=F(0)
            for _,r in states:
                l=max(0,min(m-3*k,(2*(m-6*k+r)+1)//3))
                tail=m-3*k-l
                mean+=F(2)**(r-3*k+max(0,tail-1))
            total=0
            for x in range(1<<m):
                c=[0]*3
                assert list(translation(n,left,right,x<<j,D<<j,0,n,[(0,0)],n,c,k))==[x<<j]
                total+=c[2]
            assert total==mean*(1<<m),(n,m,k,total,mean)
            checked+=1<<m;cases+=1
    print('exact relaxed-lift means on extremal digits',cases,'target lists',checked)


def growing():
    rng=Random(1717)
    checked=0
    for T in (2,7,16,32,64):
        n=64*T;a,b=shifts(n);N=1<<n;mask=N-1
        d=round(.313983468*n);s=n-a+d;q=s-b
        k1=rng.getrandbits(n)|1
        k2=((rng.getrandbits(q)<<(n-q))+(rng.getrandbits(T)|1))%N
        G,base,free=chain_instance(n,d,k1,k2,rng.getrandbits(n),rng.getrandbits(n))
        for _ in range(40):
            u=base|(rng.getrandbits(n)&free)
            y=lambda v:k1*((v&mask)^((v&mask)>>a))%N
            yl,yh=y(u),y(u+G)
            wl,wh=yl^(yl>>b),yh^(yh>>b)
            off=((wh>>q)%(1<<(n-s)))-((wl>>q)%(1<<(n-s)))
            assert (mix(u+G,n,k1,k2)-mix(u,n,k1,k2)-(1<<s)-(k2*off<<q))%N==0
            checked+=1
        z=(rng.getrandbits(a-d)<<d);z|=z<<a
        G=(N-(1<<d)-2*z)%N;p=b+d+1;low=(1<<(b-d))-1
        k1=low+(rng.getrandbits(n-p)<<p);k2=rng.getrandbits(n)|1
        L=n-a-b;cm=-low*(1<<L)
        for _ in range(40):
            v=rng.getrandbits(d);u=z+v;V=low*((1<<d)-1-v)
            got=mix(u+G,n,k1,k2)-mix(u,n,k1,k2)
            expect=k2*(cm+2*(V&~cm)-low*((1<<d)-1))
            assert (got-expect)% (1<<(d+1))==0
            checked+=1
    print('physical chain and projected formulas through 4096 bits',checked)


if __name__=='__main__':
    for mode in sys.argv[1:] or ('local','rates','spread','structural','root_barrier','sharp_hulls','growing'):
        globals()[mode]()
