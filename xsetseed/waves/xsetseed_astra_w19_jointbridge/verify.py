"""Deterministic whole-domain and native output-section comparisons."""
import argparse
import csv
import random
import sys
from bridge import band, compile_chart, mask


METHODS = ("scalar", "two-bands", "two-scalars", "tail", "tilt", "index",
           "cascade", "two-rays", "spill","pair-index")


def instance(n, name):
    rng = random.Random(190927 * n + 37 * METHODS.index(name))
    N, b = 1 << n, (27*n + 32)//64
    B, h = 1 << b, n-2*b
    I, G = rng.getrandbits(n) | 1, rng.getrandbits(n)
    rel = []
    d, index, index_v = 1, 1, 1
    if name in METHODS[:3]:
        kind = "scalar"
        top = 2 if n==64 else max(1, n//7)
        cap = n-top
        s = n-b if n < 64 else 46
        if name == "two-bands":
            d, A = (1 if n <= 15 else 3), -1
            gap = cap-s
            w = max(1, min(3,(gap-1)//2))
            last=min(3,gap-w-1)
            sides = [dict(top=top, bands=[(s,w),(s+w+1,last)]),
                     dict(top=top-1, bands=[(s, max(1,w-1)),(s+w+1,last)])]
        else:
            d, A = (3, -5) if n%2 else (5, 3)
            if name=="two-scalars" and n<=16:d,A=3,-3 if n%2 else 5
            if n == 64 and name == "scalar":
                # Actual low-14 production certificate.
                top,cap,s,d,A = 4,60,46,13,-25
            w = max(2,min(cap-s, n//6,6))
            sides = [dict(top=top,bands=[(s,w)]),
                     dict(top=top,bands=[(s, max(1,w-(n%2)))])]
        p = cap-s
        J = A*pow(d,-1,1<<p) % (1<<p) | (rng.getrandbits(n-p)<<p)
        C = 0
        if name == "two-scalars":
            den, rr = (3 if n%2 else 5), (7 if n%2 else -3)
            pos=s-b
            p1=cap-pos
            I=rr*pow(den,-1,1<<p1)%(1<<p1) | (rng.getrandbits(n-p1)<<p1)
            from bridge import closure
            L=min(p,(max(1,abs(A)*(mask(sides[0]["bands"][0][1])//d))-1).bit_length())
            lost=closure(band(cap,top)|band(s,L),b)&mask(s)
            destination=f"bit{pos}" if lost>>pos&1 else "z0"
            if pos==0 and lost&1:
                destination="spill"
            # Both branches must declare this ray even when their erased windows differ.
            sides[1]=sides[0].copy()
            rel=[dict(pivot=destination,Q=den)]
        if n==64 and name=="scalar":
            I=pow(0xbf58476d1ce4e5b9,-1,N)
            J=pow(0x94d049bb133111eb,-1,N)
            G=0x9e3779b97f4a7c15
    else:
        kind="limbs"
        top=0 if name in ("tail","spill","two-rays","pair-index") else max(1,h//3)
        tau=max(1,n//30) if name=="tail" else 0
        s=h-top+tau
        w=max(2,n//9) if n<64 else 4
        if name=="pair-index":w=min(4,max(2,n//5))
        cap=n-top
        p=cap-s
        A,C=(rng.randrange(1,1<<max(2,b//2))|1), -(rng.randrange(1,1<<max(2,b//2))|1)
        if name=="tail" and n==64:A,C=1663,-1889
        if name=="tilt" or name=="index":
            C=A
            den=3 if n%2 else 4
            D,H,E=3,-1,-5
            if n==64:
                A=C=19463
                den,D,H,E=9,177501,1,16789561
            I=E*pow(B*(den*C-H)-D,-1,1<<p)%(1<<p) | (rng.getrandbits(n-p)<<p)
            rel=[dict(pivot="u",Q=den,into=dict(main=D,high=H))]
            if name=="index": index=den
        elif name=="cascade":
            rel=[dict(pivot="u",Q=4,into=dict(v=-1,main=1,high=-1)),
                 dict(pivot="rem0",Q=2,into=dict(high=1)),
                 dict(pivot="v",Q=3,into=dict(main=-1))]
        elif name in ("two-rays","pair-index"):
            i=3 if n%2 else -3
            I=B+i
            if name=="two-rays" and n==64:
                A=(1<<17)|rng.getrandbits(17)|1
                C=-((1<<17)|rng.getrandbits(17)|1)
            if name=="pair-index":index,index_v=(2,4) if n%2 else (4,2)
            rel=[dict(pivot="u",Q=index,into=dict(main=index*i*C)),
                 dict(pivot="v",Q=index_v,into=dict(main=index_v*i*A)),
                 dict(pivot="spill",Q=1)]
        elif name=="spill":
            step=1<<max(1,b//3)
            factor=1<<(b%3)
            k=1 if n<64 else 3
            A=C=step*step-step*k+k*k
            den=3 if n%2 else 5
            I=(-step-k-B*factor*k**3)*pow(den,-1,N)%N
            rel=[dict(pivot="u",Q=factor*den,into=dict(main=den)),dict(pivot="spill",Q=den)]
        J=(A+B*C)%(1<<p) | (rng.getrandbits(n-p)<<p)
        sides=[dict(top=top,bands=[(s,w),(s+b,w)]),
               dict(top=top,bands=[(s,w),(s+b,w)])]
    spec=dict(kind=kind,n=n,K1=pow(I,-1,N),K2=pow(J,-1,N),G=G,d=d,A=A,C=C,
              sides=sides,relations=rel,index=index,index_v=index_v)
    return compile_chart(spec)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--widths",nargs="+",type=int,default=[*range(12,25),64])
    p.add_argument("--methods",nargs="+",choices=METHODS,default=METHODS)
    args=p.parse_args()
    w=csv.writer(sys.stdout,lineterminator="\n")
    w.writerow(("method","matrix","target","n","left_bits","hole_nullity","linear_label_bits","mixed_nullity","records","queries",
                "mixed_lifts","solutions"))
    for n in args.widths:
        for name in args.methods:
            j=METHODS.index(name)
            chart=instance(n,name)
            matrix=("dense","shared","singular","dense","leftonly")[(n+j)%5]
            if 21<=n<=24 and name in ("two-bands","index"):
                matrix="shared" if n%2 else "leftonly"
            target="uniform" if (n+j)%3==0 else "plant"
            active=None
            if n==64:
                rng=random.Random(3309+j)
                active=[]
                for bits in chart.holes:
                    while bits.bit_count()<max(17,chart.holes[0].bit_count(),chart.holes[1].bit_count()):
                        bits|=1<<rng.randrange(n)
                    active.append(bits)
                target="plant"
            result=chart.run(matrix,target,active=active,salt=91*n+j)
            w.writerow((name,matrix,target,*result.strip().split(",")))
            sys.stdout.flush()


if __name__=="__main__":
    main()
