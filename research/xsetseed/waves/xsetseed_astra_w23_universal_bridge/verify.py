"""Compare the complete sorted lists, including duplicate emissions, to a separate C++ scan."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from random import Random

import folded
import paired
import trace
from folded22 import chart as original
from primitives import Elim, invshift, lin, matrix, mix, pos, shifts

HERE=Path(__file__).resolve().parent


def columns(n,rng,kind,k1,k2,g,seeds):
    if kind!='double':
        return matrix(n,rng,kind)
    a,b=seeds
    x=mix(a,n,k1,k2)^mix(b,n,k1,k2)
    y=mix(a+g,n,k1,k2)^mix(b+g,n,k1,k2)
    vec=x|(y<<n)
    while True:
        v=[rng.getrandbits(n) for _ in range(2*n)]
        j=(vec&-vec).bit_length()-1
        v[j]=0
        v[j]=lin(v,vec)
        if len(Elim(v).order)==n:
            return v[:n],v[n:]


def compare(exe,variant,n,k1,k2,g,target,L,H,base,dirs,run,required=0,sections=((0,0),(0,0))):
    cnt=[0]*3
    found=sorted(run(cnt))
    data=[n,k1,k2,g,target,base,len(dirs),required,*sections[0],*sections[1],*dirs,*L,*H]
    out=subprocess.check_output([exe],input=' '.join(map(str,data)),text=True)
    wanted=sorted(map(int,out.split()))
    assert found==wanted,(variant,n,cnt,found[:16],wanted[:16])
    print(n,variant,1<<len(dirs),len(wanted),*cnt,sep=',',flush=True)


def check(exe,n,suite,full32):
    mask=(1<<n)-1
    rng=Random(4103*n+sum(map(ord,suite)))
    a,b=shifts(n)
    k1,k2=(rng.getrandbits(n)|1,rng.getrandbits(n)|1)
    if n==64:
        k1,k2=0xbf58476d1ce4e5b9,0x94d049bb133111eb
    one=[1<<i for i in range(n)]
    if suite=='whole':
        G=(1<<(n-4))|(1<<(n-2))
        u0=rng.getrandbits(n)
        L,H=columns(n,rng,'split' if n%2 else 'full',k1,k2,G,None)
        target=lin(L,mix(u0,n,k1,k2))^lin(H,mix(u0+G,n,k1,k2))
        secs=((0,0),(0,0))
        raw=(0,0)
        base,dirs=0,one
        if n==64:
            free=(1<<18)-1
            base=u0&~free
            raw=(mask^free,base)
            dirs=one[:18]
            known=mask^((1<<7)-1)^(((1<<11)-1)<<(n-11))
            secs=((known,mix(u0,n,k1,k2)&known),(known,mix(u0+G,n,k1,k2)&known))
        compare(exe,'whole',n,k1,k2,G,target,L,H,base,dirs,
                lambda c:trace.report(n,k1,k2,G,L,H,target,c,sections=secs,raw=raw),sections=secs)
    elif suite in ('pack','half'):
        G=1<<(n-4)
        u0=(rng.getrandbits(n)&~(7<<(n-4)))|(3<<(n-4))
        flips=(u0^((u0+G)&mask))
        base=u0&flips
        free=mask^flips
        if n==64:
            free &= (1<<19)-1
            base=u0&~free
        dirs=[1<<i for i in pos(free)]
        L,H=columns(n,rng,'split',k1,k2,G,None)
        target=lin(L,mix(u0,n,k1,k2))^lin(H,mix(u0+G,n,k1,k2))
        # Restrict binary outputs only for this forced geometric packing control.
        lo=4 if n<64 else 7
        keep=min(n//3,11) if n<64 else 10
        fixed=mask^((1<<lo)-1)^(((1<<keep)-1)<<(n-keep))
        secs=((fixed,mix(u0,n,k1,k2)&fixed),(fixed,mix(u0+G,n,k1,k2)&fixed))
        compare(exe,suite,n,k1,k2,G,target,L,H,base,dirs,
                lambda c:trace.report(n,k1,k2,G,L,H,target,c,raw=(mask^free,base),sections=secs,force=suite),
                sections=secs)
    elif suite=='high':
        for ix in (0,1):
            m=max(1,round(n*(2 if ix==0 else 6)/64))
            s=n-m
            lo=round(n*28/64)
            trial=paired.chart(n,m,lo)
            sites=trial[-1]
            pin=rng.getrandbits(s)&~sites
            top=rng.getrandbits(m)
            if n==64 and ix==0:
                pin,top=0,0
            G,base,B,sites=paired.chart(n,m,lo,pin,top)
            if ix:
                G=rng.getrandbits(n) if n!=64 else int('001'*22,2)&mask
            if ix==0 and n==64:
                assert sites.bit_count()==32
                if not full32:
                    sites=sum(1<<i for i in list(pos(sites))[:20])
                dirs=[invshift(1<<i,a,n) for i in pos(sites)]
                vbase=base^(base>>a)
                accept=lambda u: not ((u^(u>>a)^vbase)&~sites)
                u0=base^lin(dirs,rng.getrandbits(len(dirs)))
            elif n==64:
                sites=mask^((1<<(n-19))-1)
                base=rng.getrandbits(n)&~sites
                dirs=[1<<i for i in pos(sites)]
                accept=lambda u: u&~sites==base
                u0=base
            else:
                u0=base
                base,dirs,accept=0,one,lambda u: True
            L,H=columns(n,rng,'full' if ix==0 else 'split',k1,k2,G,None)
            target=lin(L,mix(u0,n,k1,k2))^lin(H,mix(u0+G,n,k1,k2))
            compare(exe,'high'+str(ix),n,k1,k2,G,target,L,H,base,dirs,
                    lambda c:paired.stratum(n,k1,k2,G,m,L,H,target,c,accept=accept),required=s)
    elif suite=='multi':
        m=max(2,round(8*n/64))
        s=n-m
        j=n-a
        P=((0xb5|(1<<(m-1)))%(1<<m))<<s
        B=invshift(P,a,n)
        base=rng.getrandbits(n)
        G=(B-2*(base&B))&mask
        u0=base
        r=0
        accept=lambda u: True
        if n==64:
            delta=k1*((P>>s)-2*((base&P)>>s))%(1<<m)
            assert delta.bit_count()>=3
            sites=[i for i in range(j,n) if not (invshift(1<<i,a,n)&B)][:18]
            dirs=[invshift(1<<i,a,n) for i in sites]
            free=sum(1<<i for i in sites)
            vbase=base^(base>>a)
            accept=lambda u: not ((u^(u>>a)^vbase)&~free)
            u0=base^lin(dirs,rng.getrandbits(len(dirs)))
            r=j-b
        else:
            base,dirs=0,one
        L,H=columns(n,rng,'split',k1,k2,G,None)
        xl=mix(u0,n,k1,k2)
        target=lin(L,xl)^lin(H,mix(u0+G,n,k1,k2))
        compare(exe,'multi',n,k1,k2,G,target,L,H,base,dirs,
                lambda c:paired.stratum(n,k1,k2,G,m,L,H,target,c,r=r,low=xl% (1<<r),accept=accept),required=s)
    elif suite=='unit':
        d=max(1,min(a-1,b,round(n*24/64)))
        j=n-a
        m=a-d
        sites=((1<<d)-1)<<j
        pin=rng.getrandbits(j)
        top=((1<<m)-1-pow(k1,-1,1<<m))//2
        G,base,_,actual=paired.chart(n,m,j,pin,top)
        assert actual==sites
        dirs=[invshift(1<<i,a,n) for i in pos(sites)]
        left=base^lin(dirs,rng.getrandbits(d))
        right=left^dirs[-1]
        L,H=columns(n,rng,'double',k1,k2,G,(left,right))
        target=lin(L,mix(left,n,k1,k2))^lin(H,mix(left+G,n,k1,k2))
        compare(exe,'unit',n,k1,k2,G,target,L,H,base,dirs,
                lambda c:paired.unit_child(n,d,pin,k1,k2,L,H,target,c))
    elif suite=='folded':
        G,free=original(n)
        # The one-bit gap exercises the additional lifts even when asymptotic cuts round together.
        p=max(b,free.bit_length(),round(27.92*n/64))
        z=min(n-p,round(18.05*n/64))
        j=n-min(n,max(p+z,p+b))
        l=max(0,j-1)
        k1=1|((rng.getrandbits(n-p)|1)<<p)
        k2=1|((rng.getrandbits(n-p)|1)<<p)
        dirs=[1<<i for i in pos(free)]
        u0=rng.getrandbits(n)&free
        L,H=columns(n,rng,'double',k1,k2,G,(u0,u0^dirs[-1]))
        target=lin(L,mix(u0,n,k1,k2))^lin(H,mix(u0+G,n,k1,k2))
        compare(exe,'folded',n,k1,k2,G,target,L,H,0,dirs,
                lambda c:folded.report(n,k1,k2,p,z,l,L,H,target,c))
    else:
        raise ValueError(suite)


def check_cli(exe):
    n,k1,k2=12,395,1739
    a,b=shifts(n)
    mask=(1<<n)-1
    rng=Random(326)
    L,H=matrix(n,rng,'split')
    cases=[]
    for low,upper in [('001','010'),('0001','0010'),('01','001'),('0','01'),('0','10')]:
        G=sum(int((low if i<a else upper)[(i if i<a else i-a)%len(low if i<a else upper)])<<i for i in range(n))
        cases.append(('whole-'+low+'-'+upper,dict(kind='whole',G=G),G,0,[1<<i for i in range(n)],0))
    G,base,B,sites=paired.chart(n,2,n-a)
    cases.append(('high',dict(kind='high',G=G,m=2),G,0,[1<<i for i in range(n)],n-2))
    d=a-2
    top=(3-pow(k1,-1,4))//2
    G,base,B,sites=paired.chart(n,2,n-a,0,top)
    cases.append(('unit',dict(kind='unit',d=d),G,base,[invshift(1<<i,a,n) for i in pos(sites)],0))
    G,free=original(n)
    p=max(b,free.bit_length())
    cases.append(('folded',dict(kind='folded',p=p,z=3,l=0,K1=1+(3<<p),K2=1+(5<<p)),
                  G,0,[1<<i for i in pos(free)],0))
    k,s,u=1,2*b-1,2
    cases.append(('unit-band',dict(kind='unit-band',k=k,s=s,u=u,K2=1+(5<<(n-k-s)),G=891),
                  891,0,[1<<i for i in range(n)],0))
    for name,spec,G,base,dirs,required in cases:
        spec=dict(n=n,K1=k1,K2=k2)|spec
        rows=[[sum(((c>>j)&1)<<i for i,c in enumerate(cols)) for cols in (L,H)] for j in range(n)]
        u0=base if required else base^lin(dirs,rng.getrandbits(len(dirs)))
        target=lin(L,mix(u0,n,spec['K1'],spec['K2']))^lin(H,mix(u0+G,n,spec['K1'],spec['K2']))
        request=dict(spec,target=target,rows=rows)
        result=subprocess.check_output([sys.executable,'-B',str(HERE/'solve.py'),'-'],input=json.dumps(request),text=True)
        words=list(map(int,result.split()))
        assert words==sorted(words)
        compare(exe,name,n,spec['K1'],spec['K2'],G,target,L,H,base,dirs,lambda _:words,required)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--widths',type=int,nargs='+',default=[*range(12,25),64])
    ap.add_argument('--suites',nargs='+',default=['whole','pack','half','high','multi','unit','folded'])
    ap.add_argument('--full32',action='store_true',help='scan all native 2^32 raw vertices in the large affine chart')
    ap.add_argument('--cli',action='store_true',help='compare the JSON entry points and periodic whole-domain controls')
    args=ap.parse_args()
    with tempfile.TemporaryDirectory(dir=HERE) as scratch:
        exe=Path(scratch)/'oracle'
        subprocess.run(['c++','-std=c++20','-O3','-march=native',str(HERE/'oracle.cpp'),'-o',str(exe)],
                       env=dict(os.environ,TMPDIR=scratch),check=True)
        print('n,suite,oracle_points,answers,count0,count1,count2')
        if args.cli:
            check_cli(exe)
        else:
            for n in args.widths:
                for suite in args.suites:
                    check(exe,n,suite,args.full32)
