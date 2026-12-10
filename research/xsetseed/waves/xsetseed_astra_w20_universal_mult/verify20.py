"""Independent full-domain and native sorted-list comparisons."""
import argparse
import csv
import random
import sys
from charts import PROD, band, bridge, center, discover_first, mask, run, smooth_factors

METHODS=("three","denominator","first","cyclotomic","paired","two-stage","cover","double","joint-cover","production-scalar","smooth","production-limbs","production-split","divided-limbs")


def make(n, name):
    rng=random.Random(2000107*n+METHODS.index(name))
    a,b=(30*n+32)//64,(27*n+32)//64
    h, B, N=n-2*b,1<<b,1<<n
    I,J,G=rng.getrandbits(n)|1,rng.getrandbits(n)|1,rng.getrandbits(n)
    if name in ("three","denominator"):
        k=min(h-1,max(2,n//10))
        c=n-k
        s=c-b
        width=max(2,min(7,k+1))
        d=1 if name=="three" else 3
        if n==64:
            k,width,d=(7,3,1) if name=="three" else (7,5,5)
            c,s=n-k,n-k-b
        # The first two independent digit positions lie inside the top-copy window.
        off=max(1,min(3,k//2))
        highoff=min(b-1,max(k+1,(b+k)//2))
        lo,mid=(1 if n%2 else -1),rng.choice((-1,1))
        if n==64:lo,mid,off=(3,-1,3) if d==1 else (3,1,2)
        if k==1:mid=-lo
        upper=rng.choice((-1,1))*(3 if n>=20 else 1)
        terms=[(0,lo),(off,mid),(highoff,upper)]
        # At small rounded widths the low terms may meet the identity boundary.
        # The grouped low digit still fits if its raw quotient is shortened.
        abs_low=abs(lo+(mid<<off))
        width=min(width, max(w for w in range(1,width+1) if abs_low*(mask(w)//d)<=1<<k))
        J=(sum(v<<o for o,v in terms)*pow(d,-1,B))%B | (rng.getrandbits(n-b)<<b)
        sides=[dict(start=s,width=width,d=d,high=n-b,terms=terms),
               dict(start=s,width=max(1,width-(n%2)),d=d,high=n-b,terms=terms)]
        spec=dict(top=k,sides=sides)
    elif name in ("production-limbs","production-split"):
        I,J,G=pow(PROD[0],-1,N),pow(PROD[1],-1,N),PROD[2]%N
        if name=="production-limbs":
            s=12 if n==64 else h+1
            P=n-s
            A=center(J,B)
            C=center((J-A)//B,1<<(P-b))
            w=min(4,P-b)
            spec=dict(kind="limbs",A=A,C=C,sides=[dict(top=0,bands=[(s,w),(s+b,w)])]*2)
        else:
            k=9 if n==64 else max(1,h//2)
            s=n-k-b
            d=3
            w=4 if n==64 else min(3,k+1)
            val=center(d*J,B)
            lo=center(val,1<<k)
            terms=[(0,lo),(k,(val-lo)>>k)]
            spec=dict(top=k,sides=[dict(start=s,width=w,d=d,high=n-b,terms=terms)]*2)
    elif name=="divided-limbs":
        k,s=0,h+1
        p=n-s
        d=3 if n<64 else 5
        A=1 if n%2 else -3
        C=-1 if n%2 else 3
        w=min(max(2,n//5),p-b)
        if n==64:s,p,A,C,w=12,52,1153,-1581,5
        J=(A+B*C)*pow(d,-1,1<<p)%(1<<p) | (rng.getrandbits(n-p)<<p)
        spec=dict(kind="divided-limbs",top=k,d=d,A=A,C=C,
                  sides=[dict(bands=[(s,w),(s+b,w)]),dict(bands=[(s,w),(s+b,max(1,w-1))])])
    elif name=="production-scalar":
        k=1 if n==64 else max(1,n//14)
        p=5 if n==64 else max(1,n//10)
        I,J,G=pow(PROD[0],-1,N),pow(PROD[1],-1,N),PROD[2]%N
        s=n-k-p
        r=center(J,1<<p)
        sides=[dict(start=s,width=p,d=1,high=s,terms=[(0,r)])]*2
        pre=bridge.closure(band(n-k,k)|band(s,p),b)&mask(s)
        cover=min(6,(pre&-pre).bit_length()-1)
        spec=dict(top=k,sides=sides,cover=cover)
    elif name=="joint-cover":
        k=0
        s=min(h+1,b-2)
        w=min(3,max(1,b-s-1))
        r=1
        d,Q,H,E=1,1,1,3
        if n==64:
            w,r,d,Q,H,E=4,2075,13721,9,3,(1<<31)+31
        p=n-s
        I=E*pow(B*(Q*r-H)-d,-1,1<<p)%(1<<p) | (rng.getrandbits(n-p)<<p)
        J=(r*(1+B))%(1<<p) | (rng.getrandbits(n-p)<<p)
        cover=min(9,s)
        G&=~(mask(cover)|(mask(cover)<<a))
        search=dict(pivot="u",qmin=max(1,Q-2),qmax=Q+2,main=d,high=H,residual=abs(E))
        spec=dict(kind="joint-cover",top=k,A=r,C=r,cover=cover,
                  sides=[dict(top=k,bands=[(s,w),(s+b,w)])]*2,tilt_search=[search])
    elif name=="double":
        p=5 if n==64 else max(2,h-1)
        k=h-p
        s=2*b
        d=3 if p>=4 else 1
        r=1 if n%2==0 else -1
        den=3 if p>=5 else 1
        w=p-1
        e0,e1=3 if p>=4 else 1,1
        first_e=e0+(e1<<(p+b))
        I=first_e*pow(den-B*r,-1,1<<(p+2*b))%(1<<(p+2*b)) | (rng.getrandbits(k)<<(p+2*b))
        J=r*pow(d,-1,1<<p)%(1<<p) | (rng.getrandbits(n-p)<<p)
        sides=[dict(start=s,width=w,d=d,high=s,terms=[(0,r)])]*2
        spec=dict(top=k,sides=sides,relations=[(s-2*b,den,[(s-b,r)]),(s-b,den,[("retained",1)])])
    elif name=="cover":
        k=max(1,h//2)
        cover=min(6,h-k)
        if n==64: I,J,G=pow(PROD[0],-1,N),pow(PROD[1],-1,N),PROD[2]
        sides=[dict(start=0,width=0,d=1,high=n-b,terms=[])]*2
        spec=dict(top=k,sides=sides,cover=cover)
    elif name=="first":
        k=max(1,min(h-1,(8*n+32)//64))
        s=h-k
        q=3 if n<18 else 5 if n<64 else 79
        H=1 if n<64 else 43
        E=(rng.randrange(1, max(3,1<<(b//2)))|1) if n<64 else (1<<29)+181
        I=E*pow(q-B*H,-1,B*B)%(B*B) | (rng.getrandbits(h)<<(2*b))
        assert (I*(q-B*H)-E)%(B*B)==0
        if n==12:
            q,H=discover_first(I,b,q,abs(E))
        sides=[dict(start=0,width=0,d=1,high=n-b,terms=[])]*2
        spec=dict(top=k,sides=sides,relations=[(s,q,[(s+b,H)])])
    elif name in ("cyclotomic","smooth"):
        k=0
        if name=="smooth":
            m=min(16,1<<(b.bit_length()-1))
            degree=max(1,(5*m+8)//16)
            z,r0=smooth_factors(b,m,degree,1)
            den=3 if n>=18 else 1
            I=(-z+B)*pow(den,-1,N)%N
            A=C=r0
            q=den
        elif n==64:
            # Direct finite factor with nonzero spill and both live quotients.
            z,r0,e=min(((z,r,z*r-B) for z in range(283,501,2)
                        for r in range((B//z-4)|1,(B//z+6)|1,2)),
                        key=lambda a:(abs(a[2]),abs(a[1]-390000)))
            den=3
            I=(-z-B*e)*pow(den,-1,N)%N
            A=C=r0
            q=den
        else:
            # Use the exact factorization at all rounded widths, choosing an
            # even base in a divisor of b so the finite quotient is productive.
            z=3
            A=C=(B//z)|1
            e=z*A-B
            den=1 if n<18 else 3
            I=(-z-B*e)*pow(den,-1,N)%N
            q=den
        assert (I*(q*B*A-den)-z)%(B*B)==0
        w=4 if n==64 else min(b,max(2,n//6))
        J=(A+B*C)%(B*B)|(rng.getrandbits(h)<<(2*b))
        spec=dict(kind="limbs",A=A,C=C,sides=[dict(top=0,bands=[(h,w),(h+b,w)])]*2,
                  relations=[dict(pivot="u",Q=q,into=dict(main=den)),dict(pivot="spill",Q=den)])
    elif name=="paired":
        k=1 if n<64 else 2
        s=h-k+(1 if n<64 else 3)
        p=n-k-s
        base=(rng.getrandbits(max(1,b//2-1))|1)
        A,C=5*base+2,3*base+1
        D,E=3,-5 if n<64 else (1<<22)+13
        I=E*pow(B*(15*base)-D,-1,1<<p)%(1<<p) | (rng.getrandbits(n-p)<<p)
        J=(A+B*C)%(1<<p) | (rng.getrandbits(n-p)<<p)
        w=min(p-b,max(3,n//8)) if n<64 else 5
        spec=dict(kind="limbs",A=A,C=C,sides=[dict(top=k,bands=[(s,w),(s+b,w)])]*2,
                  relations=[dict(pivot="u",Q=5,into=dict(main=D,high=5)),
                             dict(pivot="v",Q=3,into=dict(main=D,high=6))])
    else:
        # The two lows to which the independent certificates apply are c-s
        # and c-s+b. The upper digits of both inverses stay free.
        k=max(1,(6*n+32)//64)
        c=n-k
        p=max(2,(3*n+32)//64)
        s=c-p
        d,r,den,e=(3,1,3,5)
        J=r*pow(d,-1,1<<p)%(1<<p) | (rng.getrandbits(n-p)<<p)
        I=e*pow(den,-1,1<<(p+b))%(1<<(p+b))|(rng.getrandbits(n-p-b)<<(p+b))
        w=min(p,3)
        sides=[dict(top=k,bands=[(s,w)])]*2
        L=min(p,max(0,(max(1,abs(r)*(mask(w)//d))-1).bit_length()))
        # Select the actual run for the middle band, including an adjacent top shadow.
        lost=bridge.closure(band(c,k)|band(s,L),b)&mask(s)
        pos=s-b
        rel=[] if not (lost>>pos)&1 else [dict(pivot="bit"+str(pos),Q=den)]
        spec=dict(kind="scalar",A=r,d=d,sides=sides,relations=rel)
    return dict(spec,n=n,K1=pow(I,-1,N),K2=pow(J,-1,N),G=G)


def verify(n,name):
    spec=make(n,name)
    i=METHODS.index(name)
    family=("shared","singular","dense","leftonly","dense")[(n+i)%5]
    target="uniform" if n<64 and (n+i)%3==0 else "plant"
    salt=n*317+i
    if "kind" not in spec or name in ("joint-cover","divided-limbs"):
        if name in ("joint-cover","divided-limbs"):
            span=n if n<64 else (19 if name=="joint-cover" else 20)
        else:
            span=n if n<64 else max(19,2*(spec["top"]+min(side["width"] for side in spec["sides"])))
        out=run(spec,family,target,salt,span=span).strip().split(",")
        return [name,n,family,target,1<<span,*out[-3:]]
    chart=bridge.compile_chart(spec)
    active=None
    if n==64:
        rng=random.Random(salt)
        active=[]
        for v in chart.holes:
            while v.bit_count()<17:v|=1<<rng.randrange(64)
            active.append(v)
    out=chart.run(family,target,salt,active=active).strip().split(",")
    return [name,n,family,target,1<<int(out[1]),out[-4],out[-2],out[-1]]


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--widths",type=int,nargs="+",default=[*range(12,25),64])
    parser.add_argument("--methods",choices=METHODS,nargs="+",default=METHODS)
    args=parser.parse_args()
    writer=csv.writer(sys.stdout,lineterminator="\n")
    writer.writerow(("method","n","matrix","target","oracle_points","records","physical_checks","answers"))
    for n in args.widths:
        for name in args.methods:
            writer.writerow(verify(n,name))
            sys.stdout.flush()
