"""Independent forward scans, native output sections, and overlapping raw list checks."""
import argparse
from random import Random
import numpy as np
from hulls import (Elim, band, chain_cube, chain_instance, folded_cube, lin, mix, nominal_cube,
                   nominal_fold, pos, shifts, signed_mask, translation, unmix)
from solvers import saddle
from packed import join
from audit import domain, forward, matrix, table, vinv, vmul

U=np.uint64


def oracle(n,k1,k2,g,left,right,target,raw=None,box=None,D=None,coarse=None):
    mask=(1<<n)-1
    lt,rt=table(left),table(right)
    chunks=domain(*(raw or (0,mask))) if box is None else (vinv(x,n,k1,k2) for x in domain(*box[0]))
    answers=[]
    for u in chunks:
        x,y=forward(u,n,k1,k2)
        h,hy=forward(u+U(g),n,k1,k2)
        ok=(vmul(x,lt)^vmul(h,rt))==U(target)
        if box:
            ok &= (h&U(mask^box[1][1]))==U(box[1][0])
        if D is not None:
            ok &= ((h-x)&U(mask))==U(D)
        if coarse:
            r,delta=coarse
            ok &= ((hy-y)&U((1<<r)-1))==U(delta)
        answers.extend(map(int,u[ok]))
    return sorted(answers)


def overlap(n,k2,D,parts,end,exterior,left,right,target,counts):
    """Explicit raw pre-final pieces, one shared bit at each seam, then affine high lift."""
    l=end//2
    mask=(1<<n)-1
    wm=(1<<l)-1
    delta=pow(k2,-1,1<<l)*D & wm
    cuts=[l*i//parts for i in range(parts+1)]
    def merged(i,j):
        if j-i==1:
            lo,hi=cuts[i:j+1]
            start=max(0,lo-1)
            for z in range(1<<(hi-start)):
                raw=z<<start
                yield raw,(raw&band(lo,hi))*k2 & wm
            return
        mid=(i+j)//2
        aa=list(merged(i,mid))
        bb=list(merged(mid,j))
        shoulder=1<<(cuts[mid]-1)
        for a,va in aa:
            for b,vb in bb:
                if (a^b)&shoulder==0:
                    yield a|b,(va+vb)&wm
    dirs=[((1<<n)|1)<<i for i in range(l,end)]
    dirs += [1<<(n+i) for i in range(l+1,end)]
    def syn(v):
        return lin(left,v&mask)^lin(right,v>>n)
    elim=Elim(list(map(syn,dirs)))
    for raw,low in merged(0,parts):
        counts[0]+=1
        # The second pre-final word is coupled by ordinary digit carries.
        c=0
        lowh=0
        for lo,hi in zip(cuts,cuts[1:]):
            radix=1<<(hi-lo)
            z=(raw>>lo)%radix+(delta>>lo)%radix+c
            c=z//radix
            lowh=(lowh+k2*((z%radix)<<lo))&wm
        assert lowh==(low+D)&wm
        ci=(low+(D&wm))>>l
        for ce in (0,1) if end<n else (0,):
            hx=exterior
            hh=(((exterior>>end)+(D>>end)+ce)<<end)&mask
            v=(hx|low)|((hh|lowh|(D&band(l,end))^(ci<<l))<<n)
            key,code=elim.reduce(target^syn(v))
            if key:
                continue
            for sel in elim.lifts(code):
                pair=v
                for i in pos(sel):
                    pair^=dirs[i]
                counts[2]+=1
                x,h=pair&mask,pair>>n
                if (x+D)&mask==h:
                    yield x


def main(n,which):
    R=Random(0x17A000+n)
    a,b=shifts(n)
    N=1<<n
    mask=N-1
    def emit(name,ref,got,volume,counts):
        hits=sorted(got)
        assert hits==ref,(n,name,hits[:8],ref[:8],len(hits),len(ref))
        print(n,name,volume,*counts,len(ref),sep=',',flush=True)

    if which=='hull':
        for i in range(3):
            k1,k2=R.getrandbits(n)|1,R.getrandbits(n)|1
            left,right=matrix(n,R,['full','split','same'][i])
            w=n if n!=64 else 22
            start=0 if n!=64 else 19
            window=band(start,start+w)
            x=R.getrandbits(n)
            base=x&~window
            D=(R.getrandbits(n-start)<<start)&mask if i!=2 else 0
            u=unmix(x,n,k1,k2)
            g=(unmix((x+D)&mask,n,k1,k2)-u)&mask
            t=lin(left,x)^lin(right,(x+D)&mask)
            if i==2:
                t=1
            box=((base,window),(0,mask)) if n==64 else None
            ref=oracle(n,k1,k2,g,left,right,t,box=box,D=D)
            counts=[0]*3
            got=(unmix(k,n,k1,k2) for k in translation(n,left,right,t,D,start,w,
                [(base% (1<<start),base>>(start+w))],n,counts,
                3 if n==64 and D and i<2 and (D>>(start+3)) else None)
                 if mix(unmix(k,n,k1,k2)+g,n,k1,k2)==(k+D)&mask)
            emit('hull-'+str(i),ref,got,1<<w,counts)
        for parts in (3,4):
            width=n if n!=64 else 18
            x=R.getrandbits(n);base=x&~((1<<width)-1);u=unmix(x,n,k1,k2)
            g=R.getrandbits(n)
            D=(mix(u+g,n,k1,k2)-x)&mask
            left,right=matrix(n,R,'split' if parts==4 else 'full')
            t=lin(left,x)^lin(right,(x+D)&mask)
            ref=oracle(n,k1,k2,g,left,right,t,box=((base,(1<<width)-1),(0,mask)) if n==64 else None,D=D)
            counts=[0]*3
            got=(unmix(v,n,k1,k2) for v in overlap(n,k2,D,parts,width,base,left,right,t,counts)
                 if mix(unmix(v,n,k1,k2)+g,n,k1,k2)==(v+D)&mask)
            emit('overlap-'+str(parts),ref,got,1<<width,counts)
    if which=='cube':
        for i in range(5):
            c=max(0,a-b) if i in (1,2) else 0
            sign=-1 if i==2 else 1
            L,top,U0,_=signed_mask(n,c,sign)
            z=R.getrandbits(n)&~U0
            if sign<0:
                z=(z&~1)|(1^((z>>a)&1))
            e=(n-b-top) if i in (2,3) else (max(0,n-b-top-1) if i==4 else 0)
            k1=(sign+((R.getrandbits(e)|int(e>0))<<(n-e)))&mask
            k2=R.getrandbits(n if i!=1 else n//2)|1
            g=(((mask^U0)-2*z)&mask)
            u=z|(R.getrandbits(n)&U0)
            left,right=matrix(n,R,'full' if i%2==0 else 'split')
            t=lin(left,mix(u,n,k1,k2))^lin(right,mix(u+g,n,k1,k2))
            if i==1: t^=1
            ref=oracle(n,k1,k2,g,left,right,t,raw=(z,U0))
            counts=[0]*3
            emit('nominal-'+str(i),ref,nominal_cube(n,c,z,k1,k2,k2,left,right,t,counts,sign),
                 1<<U0.bit_count(),counts)
        d=round(.313983468*n)
        for i in range(2):
            k1=R.getrandbits(n)|1
            s=n-a+d
            start=s-b
            height=max(1,round(n/64))
            q=R.randrange(1,1<<height,2)*(1 if i else -1)
            k2=((R.getrandbits(start)<<(n-start))+q)&mask
            g,base,free=chain_instance(n,d,k1,k2,R.getrandbits(n),R.getrandbits(n))
            left,right=matrix(n,R,'full' if i else 'split')
            u=base|(R.getrandbits(n)&free)
            t=lin(left,mix(u,n,k1,k2))^lin(right,mix(u+g,n,k1,k2))
            ref=oracle(n,k1,k2,g,left,right,t,raw=(base,free))
            counts=[0]*3
            emit('chain-'+str(i),ref,chain_cube(n,d,k1,k2,height,g,base,free,left,right,t,counts),1<<d,counts)
    if which=='fold':
        d=round(.313983468*n)
        for i in range(6):
            p=b+d+1 if i in (0,1,4) else n//2 if i in (2,5) else max(d+1,round(.43*n))
            q=(1<<(b-d))-1 if i in (0,4) else (R.randrange(1,1<<(b-d),2) if i==1 else 1)
            k1=(q+(R.getrandbits(n-p)<<p))&mask
            k2=1+(1<<(n-1)) if i!=1 else 1
            if i>=4:
                t2=max(1,round(5*n/64))
                k2=1+((R.getrandbits(t2)|1)<<(n-t2))
            first=max(d,p-a)
            seeds=R.getrandbits(a-first)<<first
            base=seeds|(seeds<<a)
            g=(N-(1<<d)-2*base)&mask
            u=base|R.getrandbits(d)
            left,right=matrix(n,R,'full' if i%2 else 'split')
            t=lin(left,mix(u,n,k1,k2))^lin(right,mix(u+g,n,k1,k2))
            if i==1: t^=1
            ref=oracle(n,k1,k2,g,left,right,t,raw=(base,(1<<d)-1))
            counts=[0]*3
            got=folded_cube(n,d,p,k1,k2,left,right,t,counts,base)
            emit('reflected-'+str(i),ref,got,1<<d,counts)
        for i in (0,1):
            c=0 if i==0 else max(0,a-b)
            _,_,free=saddle(n,c)
            base=R.getrandbits(n)&~free
            g=((mask^free)-2*base)&mask
            e=round((32 if i==0 else 38)*n/64);p=n-e
            k1=1+((R.getrandbits(e)|1)<<p)
            t2=max(1,round(5*n/64)) if i==0 else 0
            k2=1+((R.getrandbits(t2)|int(t2>0))<<(n-t2))
            left,right=matrix(n,R,'full')
            u=base|(R.getrandbits(n)&free)
            t=lin(left,mix(u,n,k1,k2))^lin(right,mix(u+g,n,k1,k2))
            ref=oracle(n,k1,k2,g,left,right,t,raw=(base,free))
            counts=[0]*3
            emit('affine-nominal-'+str(i),ref,nominal_fold(n,k1,k2,g,base,free,p,left,right,t,counts),
                 1<<free.bit_count(),counts)
    if which=='pack':
        names=['coarse','run','stride']
        if n==64:
            names.append('native-high-run')
        names.append('short-coarse')
        for i,name in enumerate(names):
            mode='coarse' if name=='short-coarse' else 'run' if name=='native-high-run' else name
            k1,k2=R.getrandbits(n)|1,R.getrandbits(n)|1
            g=R.getrandbits(n)|1
            if mode=='coarse':
                p=round(46*n/64);r=round(45.5*n/64)
                if name=='short-coarse':
                    r=max(1,round(6*n/64))
                    p=round(n-(a+r)/4)
                    if n==64:
                        k1=1+(R.getrandbits(n-p)<<p)
            elif mode=='stride':
                p=round(55.5*n/64);r=min(a,n-a,p-b)
                h=max(1,min(r-1,round(12*n/64)))
                L=min(r,h+max(1,round(8*n/64)))
                if n==64: h,L=1,3
                g=(g&~(band(0,r)|band(a,a+r)))|(R.getrandbits(h)|1)|(R.getrandbits(h)<<a)
            else:
                p=round(55.5*n/64);r=min(a,n-a)
                h=max(1,round(12*n/64))
                z=max(1,min(r-h,round(8*n/64)))
                if n==64:
                    if name=='native-high-run':
                        h,z=19,8
                        k1=(R.getrandbits(n-p)<<p)|1
                    else:
                        h,z=1,2
                g=(g&~(band(h,r)|band(h+a,r+a)))|band(h,r)
            u=R.getrandbits(n)
            if mode=='stride':
                u|=(1<<L)-1
            elif mode=='run':
                # Plant a regular point on a growing all-ones plateau.
                u|=1<<h
                u &= ~(1<<(a+h))
            xl=mix(u,n,k1,k2);xh=mix(u+g,n,k1,k2)
            left,right=matrix(n,R,'split' if i==2 else 'full')
            t=lin(left,xl)^lin(right,xh)
            if name=='short-coarse' and n%2:
                t^=1
            arg=((k1*((((u+g)&mask)^(((u+g)&mask)>>a))-(u^(u>>a))))% (1<<r)
                 if mode=='coarse' else (h,z) if mode=='run' else L)
            box=None
            if n==64:
                def side(x):
                    bits=R.sample(range(p),6)+R.sample(range(p,n),min(5,n-p))
                    f=sum(1<<i for i in bits)
                    return (x&~f,f)
                box=(side(xl),side(xh))
            c=[0]*5
            ref=oracle(n,k1,k2,g,left,right,t,box=box,coarse=(r,arg) if mode=='coarse' else None)
            got=join(n,k1,k2,g,left,right,t,p,r,mode,arg,c,box)
            emit(name,ref,got,1<<box[0][1].bit_count() if box else N,c)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['hull','cube','pack','fold'])
    p.add_argument('widths',nargs='*',type=int)
    args=p.parse_args()
    for n in args.widths or [*range(12,25),64]:
        main(n,args.mode)
