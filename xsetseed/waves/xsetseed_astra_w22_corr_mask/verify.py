"""Whole-domain forward scans, native sections, and supplied-matrix controls."""
import argparse
import csv
import json
import random
import subprocess
import sys

from solve import HERE, aligned, aligned_chart, band_chart, low, run_mask

CASES = ("mask","retained","aligned","bands3")


def instance(n, case, variant=0):
    rng = random.Random(220101*n+91*CASES.index(case)+variant)
    N, b = 1<<n, (27*n+32)//64
    I, J, G = rng.getrandbits(n)|1, rng.getrandbits(n)|1, rng.getrandbits(n)
    if case in ("mask","retained"):
        k = min(n-2*b,max(1,n//7)) if n<64 else 7+variant%2
        sites = sorted({0, min(1,k-1), k-1})
        spec = dict(kind="mask",top=k,positions=sites)
        if case=="mask" and k>=2 and (n<64 or variant):
            width=min(k,2 if n<64 else 4)
            spec["runs"]=[(0,width)]
            spec["positions"]=[k-1] if width<k else []
        if case=="retained":
            q, h = (3,-1) if k>=2 else (1,1)
            M = 1<<(2*b)
            e = rng.getrandbits(b)|1
            I = (e*pow(q-(h<<b),-1,M))%M | (rng.getrandbits(n-2*b)<<(2*b))
            spec["relation"] = [q,h]
        elif n==64 and variant==0:
            I, J, G = pow(0xbf58476d1ce4e5b9,-1,N), pow(0x94d049bb133111eb,-1,N), 0x9e3779b97f4a7c15
    else:
        top, high = (1 if n<64 else 5), n-b
        cap = n-top
        if case=="aligned":
            s, t = (high,max(2,(b-1)//2)) if n<64 else (44,5)
            w = min(3,cap-s-t,t)
            d = 3 if w>=2 else 1
            digits = [(0,1),(1,1),(t,1)] if n<64 else [(0,1),(2,1),(t,3)]
            if n==64 and variant:
                I=(1<<50)+3
            spec = dict(kind="aligned",top=top,start=s,step=t,width=w,d=d,digits=digits)
        else:
            s = high
            t = (cap-s)//3 if n<64 else 7
            w = min(t,2)
            if n==64:
                d, digits = 3, [(0,1),(2,1),(5,1)]
            elif t>=2 and w==2 and n<=20:
                d, digits = 3, [(0,1)]
            else:
                d, digits = 1, [(0,1)]
            left = [(s+j*t,w) for j in range(3)]
            right = [(pos, max(1,width-(j==1 and variant%2==1))) for j,(pos,width) in enumerate(left)]
            spec = dict(kind="bands",d=d,digits=digits,
                        sides=[dict(top=top,bands=left),dict(top=top,bands=right)])
        coeff = sum(v<<p for p,v in digits)
        p = cap-s
        J = coeff*pow(d,-1,1<<p)%(1<<p) | (rng.getrandbits(n-p)<<p)
    return dict(spec,n=n,K1=pow(I,-1,N),K2=pow(J,-1,N),G=G)


def check(n,case,variant):
    spec = instance(n,case,variant)
    j = CASES.index(case)
    family = ("dense","shared","singular","leftonly")[(n+j+variant)%4]
    target = "uniform" if (n+j+variant)%4==1 else "plant"
    salt = 1613*n+19*j+variant
    span = n if n<64 else 18+variant%2
    if case in ("mask","retained"):
        result = run_mask(spec,family,target,salt=salt,span=span)
        checks,answers,entries,merged = map(int,result.split(","))
    elif case=="aligned":
        a = aligned_chart(spec)
        span = n if n<64 else max(span,2*(a["top"]+2*a["width"]))
        result = aligned.run(a,family=family,target=target,salt=salt,span=span)
        _,entries,checks,answers = map(int,result.split(","))
        merged = ""
    else:
        chart = band_chart(spec)
        active = None
        if n==64:
            active=[]
            for bits in chart.holes:
                rng=random.Random(salt+len(active))
                while bits.bit_count()<span:
                    bits |= 1<<rng.randrange(n)
                active.append(bits)
        result = chart.run(family,target,salt=salt,active=active)
        _,bits,_,_,_,entries,_,checks,answers = map(int,result.split(","))
        assert bits==span
        merged = ""
    return case,n,variant,family,target,1<<span,checks,answers,entries,merged


def public():
    rng=random.Random(44022)
    def invoke(request):
        raw=subprocess.check_output([sys.executable,"-B",HERE/"solve.py","-"],input=json.dumps(request),text=True)
        return list(map(int,raw.split()))

    for case in CASES:
        n=14 if case=="mask" else 12
        spec=instance(n,case)
        rows=[(1<<i,rng.getrandbits(n)) for i in range(n)]
        a,b=(30*n+32)//64,(27*n+32)//64

        def mix(u):
            u &= low(n)
            y=((u^(u>>a))*spec["K1"])&low(n)
            return ((y^(y>>b))*spec["K2"])&low(n)

        def observe(u):
            l,h=mix(u),mix(u+spec["G"])
            return sum((((l&x).bit_count()^(h&y).bit_count())&1)<<i for i,(x,y) in enumerate(rows))

        for target in (observe(7),2137):
            expected=[u for u in range(1<<n) if observe(u)==target]
            assert invoke(dict(chart=spec,rows=rows,target=target))==expected
        rows=[(1<<i,1<<i) for i in range(n)]
        for target,expected in ((0,list(range(1<<n))),(1,[])):
            assert invoke(dict(chart=dict(spec,G=0),rows=rows,target=target))==expected
    print(f"{4*len(CASES)} supplied-matrix sorted lists matched")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--widths",type=int,nargs="+",default=[*range(12,25),64])
    p.add_argument("--cases",nargs="+",choices=CASES,default=CASES)
    p.add_argument("--public",action="store_true")
    args=p.parse_args()
    if args.public:
        public()
    else:
        out=csv.writer(sys.stdout,lineterminator="\n")
        out.writerow(("chart","n","variant","matrix","target","oracle_points","checks","solutions","index_entries","merged_hits"))
        for n in args.widths:
            for case in args.cases:
                for variant in range(2 if n==64 else 1):
                    out.writerow(check(n,case,variant))
                    sys.stdout.flush()
