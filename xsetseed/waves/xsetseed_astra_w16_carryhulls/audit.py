"""End-to-end answer-list checks against independent vectorized raw-word scans."""
import argparse
from random import Random

import numpy as np
from solvers import band, cube, lin, middle, mix, pos, shifts, signed_mask, stride, strip, unmix

U64=np.uint64
K1=0xbf58476d1ce4e5b9
K2=0x94d049bb133111eb


def forward(v,n,k1,k2):
    m=U64((1<<n)-1)
    a,b=shifts(n)
    v=v&m
    y=((v^(v>>a))*U64(k1))&m
    return ((y^(y>>b))*U64(k2))&m,y


def vinv(x,n,k1,k2):
    m=U64((1<<n)-1)
    for k,s in zip((k2,k1),reversed(shifts(n))):
        x=x*U64(pow(k,-1,1<<n))&m
        while s<n:
            x=x^(x>>s)
            s*=2
    return x


def table(cols):
    return [np.array([lin(cols[i:i+8], j % (1 << min(8,len(cols)-i))) for j in range(256)],dtype=U64)
            for i in range(0,len(cols),8)]


def vmul(v,t):
    out=np.zeros_like(v)
    for i,row in enumerate(t):
        out^=row[(v>>(8*i))&255]
    return out


def domain(base,mask,block=1<<18):
    bits=list(pos(mask))
    size=1<<len(bits)
    for i in range(0,size,block):
        ori=np.arange(i,min(i+block,size),dtype=U64)
        if mask==size-1:
            yield ori|U64(base)
        else:
            z=np.full_like(ori,base)
            for j,p in enumerate(bits):
                z|=((ori>>j)&1)<<p
            yield z


def matrix(n,rng,kind):
    basis=[1<<i for i in range(n)]
    for _ in range(6*n):
        a,b=rng.sample(range(n),2)
        basis[a]^=basis[b]
    if kind=='split':
        return ([v if i%2 else 0 for i,v in enumerate(basis)],
                [v if not i%2 else 0 for i,v in enumerate(basis)])
    if kind=='same':
        return basis,basis.copy()
    return basis,[rng.getrandbits(n) for _ in basis]


def audit(n, selected):
    rng=Random(0x160b00+n)
    N=1<<n
    mask=N-1
    def report(method,seed,ans,ref,volume,cnt):
        got=sorted(ans)
        assert got==sorted(ref),(method,n,got[:10],ref[:10],len(got),len(ref))
        print(n,method,seed,volume,*cnt,len(ref),sep=',',flush=True)

    for mode in ('full','split','same'):
        if 'diff' not in selected: break
        left,right=matrix(n,rng,mode)
        e=n if n<64 else 16
        start=0 if n<64 else 33
        base=0 if n<64 else rng.getrandbits(n)&~band(start,start+e)
        # Select a physical seed by inverting a word on the native slice.
        x=base | (rng.getrandbits(e)<<start)
        k1=rng.getrandbits(n)|1
        k2=rng.getrandbits(n)|1
        u=unmix(x,n,k1,k2)
        if n==64:
            # Choose the stride by independently inverting a right output with equal low bits.
            h=(x+(rng.getrandbits(n-start)<<start))&mask
            g=(unmix(h,n,k1,k2)-u)&mask
        else:
            g=0 if mode=='same' else rng.getrandbits(n)
        h=mix(u+g,n,k1,k2)
        D=(h-x)&mask
        t=(lin(left,x)^lin(right,h)) if mode!='same' or n==64 else rng.getrandbits(n) or 1
        t0,t1=table(left),table(right)
        ref=[]
        if n==64:
            for xx in domain(base,band(start,start+e)):
                # Right-branch inversion and then an independent forward left evaluation.
                hh=(xx+U64(D))&U64(mask)
                uu=(vinv(hh,n,k1,k2)-U64(g))&U64(mask)
                ok=(forward(uu,n,k1,k2)[0]==xx)&((vmul(xx,t0)^vmul(hh,t1))==t)
                ref.extend(map(int,uu[ok]))
        else:
            for uu in domain(0,mask):
                xx=forward(uu,n,k1,k2)[0]
                hh=forward(uu+U64(g),n,k1,k2)[0]
                ok=(((hh-xx)&U64(mask))==D)&((vmul(xx,t0)^vmul(hh,t1))==t)
                ref.extend(map(int,uu[ok]))
        cnt=[0,0,0]
        ans=[]
        for xx in strip(n,left,right,t,D,start,e,[(base% (1<<start),base>>(start+e))],n,cnt):
            uu=unmix(xx,n,k1,k2)
            if mix(uu+g,n,k1,k2)==(xx+D)&mask:
                ans.append(uu)
        report('diff-'+mode,'planted' if t==(lin(left,x)^lin(right,h)) else 'unplanted',ans,ref,1<<e,cnt)

    if 'cube' in selected:
        a,b=shifts(n)
        for i in range(5):
            c=0 if i in (0,3) else max(0,a-b)
            sign=-1 if i==4 else 1
            s,top,U,_=signed_mask(n,c,sign)
            z=rng.getrandbits(n)&~U
            if sign==-1:
                z=(z&~1)|(1^((z>>a)&1))
            e=n-b-top if i==3 else min(n-b-top,s+(i==2)) if i else 0
            corr=rng.getrandbits(e)
            k1=(sign+(((corr|int(e>0)) if i in (3,4) else corr)<<(n-e)))&mask
            height=(n//2 if i in (1,2,3) else n)
            q=rng.getrandbits(height)|1
            k2=q if i!=2 else (q+(rng.getrandbits(s)<<(n-s)))&mask
            left,right=matrix(n,rng,'split' if i==1 else 'full')
            g=(mask^U)-2*z
            u=z|(rng.getrandbits(n)&U)
            t=lin(left,mix(u,n,k1,k2))^lin(right,mix(u+g,n,k1,k2))
            if i==1: t^=1
            ref=[]
            ltab,rtab=table(left),table(right)
            for v in domain(z,U):
                xx=forward(v,n,k1,k2)[0];hh=forward(v+U64(g&mask),n,k1,k2)[0]
                ref.extend(map(int,v[(vmul(xx,ltab)^vmul(hh,rtab))==t]))
            cnt=[0,0,0]
            ans=cube(n,c,z,k1,k2,q,left,right,t,cnt,sign)
            report('cube-'+str(i),'unplanted' if i==1 else 'planted',ans,ref,1<<U.bit_count(),cnt)

    a,b=shifts(n)
    for label in (('coarse','stride','stride-good') if n==64 else ('coarse','stride')):
        method='stride' if label=='stride-good' else label
        if method not in selected: continue
        r=(min(n,round(45.5*n/64)) if method=='coarse' else min(a,n-a,max(n-2*b+1,round(29*n/64))))
        p=round(46.25*n/64) if method=='coarse' else b+r
        L=min(r,max(2,round(11*n/64)))
        h=max(1,round(3*n/64))
        k1=rng.getrandbits(n)|1;k2=(rng.getrandbits(n if method=='coarse' else n//2)|1)
        g=rng.getrandbits(n)
        if method=='stride':
            g=(g&~(band(0,r)|band(a,a+r))) | rng.getrandbits(h) | (rng.getrandbits(h)<<a)
        u=rng.getrandbits(n)
        if label=='stride-good':
            u &= ~(band(0,L)|band(a,a+L))
        elif method=='stride' and n%2==0:
            u|=(1<<L)-1
            g|=1
        xl=mix(u,n,k1,k2);xr=mix(u+g,n,k1,k2)
        left,right=matrix(n,rng,'split' if n%2 else 'full')
        t=lin(left,xl)^lin(right,xr)
        def y(v):
            v&=mask
            return k1*(v^(v>>a))&mask
        delta=(y(u+g)-y(u))% (1<<r)
        # Full domains at 12..24, noncontiguous raw OUTPUT sections at native width.
        box=None
        if n==64:
            fl=sum(1<<j for j in rng.sample(range(n),16))
            fr=sum(1<<j for j in rng.sample(range(n),16))
            box=((xl&~fl,fl),(xr&~fr,fr))
        ref=[]
        ltab,rtab=table(left),table(right)
        for v in domain(*(box[0] if box else (0,mask))):
            uu=vinv(v,n,k1,k2) if box else v
            xx,yy=forward(uu,n,k1,k2)
            hh,yh=forward(uu+U64(g),n,k1,k2)
            ok=((vmul(xx,ltab)^vmul(hh,rtab))==t)
            if method=='coarse':
                ok&=((yh-yy)&U64((1<<r)-1))==delta
            if box:
                ok&=(hh & U64(mask^box[1][1]))==box[1][0]
            ref.extend(map(int,uu[ok]))
        cnt=[0,0,0]
        if method=='coarse':
            ans=middle(n,k1,k2,g,left,right,t,p,r,delta,cnt,box)
        else:
            ans=stride(n,k1,k2,g,left,right,t,L,r,cnt,box)
        report(label,'planted',ans,ref,1<<(16 if box else n),cnt)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('width',type=int,nargs='*')
    ap.add_argument('--methods',nargs='+',default=['diff','cube','coarse','stride'])
    args=ap.parse_args()
    print('n,method,target,reference_points,list_records,affine_lifts,rare_checks,answers')
    for n in args.width or [*range(12,25),64]:
        audit(n,set(args.methods))
