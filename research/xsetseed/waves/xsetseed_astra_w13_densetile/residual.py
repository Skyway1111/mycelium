"""Audit unequal residuals with the previous wave's exact reduced-lattice axes."""
import importlib.util
import json
import subprocess
import sys
from random import Random
from audit import HERE, K1, K2, DENOM, STRIDE, lin, mask, mix, split, syndrome

sys.dont_write_bytecode=True
spec=importlib.util.spec_from_file_location("wave12joint",HERE.parent/"xsetseed_astra_w12_jointtile"/"audit.py")
prior=importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)


def run(n,k,variant,whole):
    rng=Random(130314+n*17+variant+109*k)
    rows,p,q,z,_=prior.graph(n,k,"dense",rng)
    a=(30*n+32)//64
    y=min(k,max(1,(a-2*k+1)//2))
    l,h=(y-1,y) if variant%2==0 else (y,y-1)
    k1,k2,g=(K1 if not variant else DENOM)&mask(n),K2&mask(n),STRIDE&mask(n)
    u=rng.getrandbits(n)
    origin=(mix(n,k1,k2,u)|(mix(n,k1,k2,u+g)<<n))^lin(p,rng.getrandbits(k))^lin(q,rng.getrandbits(k))
    if whole:
        origin^=lin(z,rng.getrandbits(n-2*k))
    inv1=pow(k1,-1,1<<n)
    axes=prior.axes(n,y,inv1)
    data=[n,k,l,h,int(whole),inv1,pow(k2,-1,1<<n),g,len(axes)]
    for axis in axes:
        data.extend(axis)
    for v in [origin,*p,*q,*z,*rows]:
        data.extend(split(n,v))
    run=subprocess.run([str(HERE/".residual")],input=" ".join(map(str,data)),text=True,capture_output=True,check=True)
    out=json.loads(run.stdout)
    if n<=14 and whole:
        proc=subprocess.run([str(HERE/".residual"),"solve"],input=" ".join(map(str,data)),text=True,capture_output=True,check=True)
        target=syndrome(n,rows,*split(n,origin))
        want=[u for u in range(1<<n) if syndrome(n,rows,mix(n,k1,k2,u),mix(n,k1,k2,u+g))==target]
        assert sorted(map(int,proc.stdout.split()))==want
    assert out["seeds"]>=1 and (not whole or out["oracle"]==1<<n)
    return dict(n=n,k=k,rL=l,rH=h,variant=variant,**out)


if __name__=="__main__":
    gate=sys.argv[1:]==["gate"]
    for n in ([12] if gate else [*range(12,25),64]):
        for k in ([10,11] if n==64 else [max(1,(10*n+32)//64)]):
            for variant in (range(2) if n==64 else [n%2]):
                print(json.dumps(run(n,k,variant,n<64),sort_keys=True),flush=True)
