"""Independent exhaustive oracles on reduced words and full-width physical slices."""
import argparse
from random import Random
from common import band, lin, matrix, mix, oracle, saddle_dimension, shifts
from audit import U64, domain, forward, table, vinv, vmul
from chain import instance
from rotation import report as rotation, block_family, block_report
from dense20 import report as dense
from folded20 import report as folded
from paired20 import report as paired
from windows import windows


def one(n,suite):
    rng=Random(0x20c320+n)
    a,b=shifts(n)
    d=saddle_dimension(n)
    N=1<<n
    k1,k2,G=[rng.getrandbits(n) for _ in range(3)]
    k1|=1
    k2|=1
    def compare(case,ref,ans,count,pts):
        got=sorted(ans)
        assert got==ref,(suite,n,case,ref[:15],got[:15],len(ref),len(got))
        print(f'{suite},{n},{case},{pts},{len(got)},'+','.join(map(str,count)),flush=True)
    if suite=='rotation':
        L=matrix(n,rng,'same')[0]
        R=[L[(i+n//2)%n] for i in range(n)]
        g=max(1,(a+1)//3)
        for case in range(3 if n==64 or n==12 else 1):
            k1,k2,G=(0xbf58476d1ce4e5b9,0x94d049bb133111eb,0x9e3779b97f4a7c15) if case==1 and n==64 else (k1,k2,G)
            if case==1 and n<64:
                k1=1
            if case==2:
                G=0
            free=N-1 if n<64 else (band(n-g,n)|band(n//2-g,n//2)|1<<(n//2))
            root=rng.getrandbits(n)&~free
            x=root|(rng.getrandbits(n)&free)
            from common import inverse_mixer
            u=inverse_mixer(n,k1,k2)(x)
            t=lin(L,x)^lin(R,mix(u+G,n,k1,k2))
            if n%4==1:
                t^=1
            ref=[]
            lt,rt=table(L),table(R)
            for blk in domain(root,free):
                # Always enumerate the physical seed on complete reduced domains.
                seed=blk if n<64 else vinv(blk,n,k1,k2)
                xl,_=forward(seed,n,k1,k2)
                xh,_=forward(seed+U64(G),n,k1,k2)
                ref.extend(map(int,seed[(vmul(xl,lt)^vmul(xh,rt))==U64(t)]))
            count=[0]*3
            compare(case,sorted(ref),rotation(n,k1,k2,G,L,R,t,g,count,root,free),count,1<<free.bit_count())
    if suite=='blocks':
        if n%2:
            return
        w=n//2
        g=max(1,(a+1)//3)
        def triangular(up):
            return [(1<<i)|((rng.getrandbits(w)&(band(0,i) if up else band(i+1,w))))
                    for i in range(w)]
        def composed(up):
            l,r=triangular(up),triangular(not up)
            return [lin(l,x) for x in r]
        A,B=composed(False),composed(True)
        E=[rng.getrandbits(w-g) for _ in range(w)]
        L=matrix(n,rng,'same')[0]
        R=[lin(L,c) for c in block_family(A,B,E)]
        from common import Elim,inverse_mixer
        assert all(not Elim(L[i:i+w]+R[i:i+w]).kernel for i in range(n-w+1))
        free=N-1 if n<64 else band(w-g,w)|band(n-g,n)|3
        base=rng.getrandbits(n)&~free
        v=base|(rng.getrandbits(n)&free)
        if n==64:
            # Select t and the logical section so the planted x has these coordinates.
            u=rng.getrandbits(n)
        else:
            u=v
        x=mix(u,n,k1,k2)
        t=lin(L,x)^lin(R,mix(u+G,n,k1,k2))
        _,nt=Elim(L).reduce(t)
        if n==64:
            lo=(1<<w)-1
            P=Elim(A).reduce((x^nt)&lo)[1]
            Q=(x^nt)>>w
            base=(P|(Q<<w))&~free
        lt,rt=table(L),table(R)
        at=table(A)
        ref=[]
        for values in domain(base,free):
            if n==64:
                xl=(vmul(values&U64((1<<w)-1),at)^U64(nt&((1<<w)-1)))|((values^U64(nt))&U64(band(w,n)))
                seeds=vinv(xl,n,k1,k2)
            else:
                seeds=values
            xl,_=forward(seeds,n,k1,k2)
            xh,_=forward(seeds+U64(G),n,k1,k2)
            ref.extend(map(int,seeds[(vmul(xl,lt)^vmul(xh,rt))==U64(t)]))
        count=[0]*3
        compare(0,sorted(ref),block_report(n,k1,k2,G,L,R,t,g,A,B,E,count,base,free),count,1<<free.bit_count())
    if suite=='digit':
        for case in range(2):
            r=max(0,(n%2) or (2 if n<40 else 3+n%2+1))
            w=(n-r)//2
            L,R=windows(n,r,rng)
            h=min(a,b,max(2,(20*n+32)//64)) if case==0 else max(2,(10*n+32)//64)
            if n==64 and case==0:
                h=15
            j=0 if case else min(h,n-(n-b-h+w),max(1,(6*n+32)//64))
            free=N-1 if n<64 else sum(1<<i for i in rng.sample(range(n),14))
            base=rng.getrandbits(n)&~free
            u=base|(rng.getrandbits(n)&free)
            t=lin(L,mix(u,n,k1,k2))^lin(R,mix(u+G,n,k1,k2))
            if n%5==0: t^=1
            count=[0]*3
            ref=oracle(n,k1,k2,G,L,R,t,base,free)
            compare(case,ref,dense(n,k1,k2,G,L,R,t,r,h,j,count,base,free,case==1),count,1<<free.bit_count())
    if suite=='folded':
        for case in range(2):
            if not case:
                free=(1<<d)-1
                s=rng.getrandbits(a)&~free
                base=s|(s<<a)
            else:
                # The original saddle's endpoint rounding fixes the requested d by one site.
                lo=n-a-b
                c=max(0,(d-(b-lo)+1)//2)
                free=band(0,c)|band(lo,lo+d-c)
                base=0
            G=(N-1-free-2*base)%N
            p=n//2
            z=min(n-p,max(1,((18 if case else 11)*n+32)//64))
            k1=1|(rng.getrandbits(n-p)<<p)
            e2=max(1,((19 if case else 12)*n+32)//64)
            k2=1|(rng.getrandbits(e2)<<(n-e2))
            L,R=matrix(n,rng,'split' if n%3==0 else 'full')
            u=base|(rng.getrandbits(n)&free)
            t=lin(L,mix(u,n,k1,k2))^lin(R,mix(u+G,n,k1,k2))
            if case and n%2: t^=1
            count=[0]*3
            ref=oracle(n,k1,k2,G,L,R,t,base,free)
            compare(case,ref,folded(n,k1,k2,G,base,free,p,z,L,R,t,count),count,1<<d)
    if suite=='paired':
        for case in range(3):
            s=n-a+d
            q=s-b
            p=min(n-q,max(a-d,(21*n+32)//64) if not case else ((32*n+32)//64 if case==1 else b))
            k=1 if not case else min(15 if case==1 else 5,(1<<(min(p,b)-(a-d)))-1)
            k=max(1,k|1)
            k2=k|(rng.getrandbits(n-p)<<p)
            G,base,free=instance(n,d,k1,rng.getrandbits(n),rng.getrandbits(n))
            L,R=matrix(n,rng,'split' if case==1 else 'full')
            u=base|(rng.getrandbits(n)&free)
            t=lin(L,mix(u,n,k1,k2))^lin(R,mix(u+G,n,k1,k2))
            if case==2 and n%2: t^=1
            count=[0]*3
            ref=oracle(n,k1,k2,G,L,R,t,base,free)
            compare(case,ref,paired(n,d,p,k1,k2,G,base,free,L,R,t,count),count,1<<d)
    if suite=='fixedpair':
        m=a-d
        p=(107*n+160)//320
        G,base,free=instance(n,d,1,0,0)
        for case,kind in enumerate(('full','split')):
            k1=1+(rng.getrandbits(n-m)<<m)
            k2=1+(rng.getrandbits(n-p)<<p)
            assert instance(n,d,k1,0,0)==(G,base,free)
            L,R=matrix(n,rng,kind)
            u=base|(rng.getrandbits(n)&free)
            t=lin(L,mix(u,n,k1,k2))^lin(R,mix(u+G,n,k1,k2))
            if case and n%2: t^=1
            count=[0]*3
            ref=oracle(n,k1,k2,G,L,R,t,base,free)
            compare(case,ref,paired(n,d,p,k1,k2,G,base,free,L,R,t,count),count,1<<d)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('suite',choices=['rotation','blocks','digit','paired','fixedpair','folded'])
    ap.add_argument('widths',nargs='*',type=int)
    args=ap.parse_args()
    for n in args.widths or [*range(12,25),64]:
        one(n,args.suite)
