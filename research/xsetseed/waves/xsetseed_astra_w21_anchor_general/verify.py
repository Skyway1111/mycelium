"""Compare complete sorted seed lists with an independent NumPy reference."""
import argparse
from random import Random
from prior import band, Elim, inverse_mixer, lin, matrix, mix, oracle, saddle_dimension, shifts
from audit import domain, forward, table, U64, vinv, vmul
from anchors import quadrant_matrix, reporter
import recovered_fold
import paired_spectrum


def check(n,suite):
    rng=Random(2100027+n)
    N = 1 << n
    mask = N-1
    a,b = shifts(n)
    d = saddle_dimension(n)
    def compare(tag, got, want, size, counts):
        out=sorted(got)
        assert out==want,(n,tag,len(out),len(want),out[:8],want[:8])
        print(n,tag,size,len(out),*counts,sep=',',flush=True)
    if suite=='matrix':
        g=max(1,(10*n+32)//64)
        pl,pr=n-g,n-g
        h=max(1,g//2)
        left=matrix(n,rng,'same')[0]
        if n%2==0:
            R=quadrant_matrix(n,rng)
            w=n//2
            assert len(Elim(R).order)==n
            assert all(len(Elim([(x>>s)% (1<<w) for x in R[j:j+w]]).order)==w
                       for j in (0,w) for s in (0,w))
            assert all(len(Elim([1<<i for i in range(j,j+w)]+R[j:j+w]).order)==n for j in range(w+1))
        else:
            R=[1<<((i+n//2)%n) for i in range(n)]
        right=[lin(left,v) for v in R]
        cases = ['cross'] if n not in (12,64) else ['cross','split','unequal','lifts']
        if n==64:
            cases.append('rank_one')
        for case in cases:
            if case=='rank_one':
                from audit21 import partial_fixture
                g,h=9,4
                pl=pr=n-g
                right=[lin(left,x) for x in partial_fixture()]
            if case=='lifts':
                right=left.copy()
            k1,k2,G = (rng.getrandbits(n)|1,rng.getrandbits(n)|1,rng.getrandbits(n))
            if n==64 and case=='cross':
                k1,k2,G=0xbf58476d1ce4e5b9,0x94d049bb133111eb,0x9e3779b97f4a7c15
            if case=='lifts' and n==12:
                G=0
            pm=pr if case!='unequal' else pr-1
            # Different branches may assign a retained high bit to its own record.
            moved=band(pl,n-h)
            other=band(pm,n-h)
            keep=(moved & -moved) if case=='split' else 0
            first=((1<<pl)-1)|keep|((other & ~keep)<<n)
            second=(moved & ~keep)|(((1<<pm)-1|keep)<<n)
            if case=='split' and n==64:
                first ^= 1<<(n+pm+2)
            if case=='cross' and n%2==0:
                first=((1<<pl)-1)|(band(pm,n)<<n)
                second=band(pl,n)|(((1<<pm)-1)<<n)
            counts=[0,0,0]
            x=rng.getrandbits(n)
            u=inverse_mixer(n,k1,k2)(x)
            target=lin(left,x)^lin(right,mix(u+G,n,k1,k2))
            if n%4==1:
                target^=1
            if n<64:
                ref=oracle(n,k1,k2,G,left,right,target,0,mask)
                section=None
                size=N
            else:
                f=band(pl,n)|band(15,22)
                section=mask^f, x&~f
                rt,lt=table(right),table(left)
                ref=[]
                for xl in domain(section[1],f):
                    seeds=vinv(xl,n,k1,k2)
                    xh,_=forward(seeds+U64(G),n,k1,k2)
                    ref.extend(map(int,seeds[(vmul(xl,lt)^vmul(xh,rt))==U64(target)]))
                ref.sort()
                size=1<<f.bit_count()
            compare(case,reporter(n,k1,k2,G,left,right,target,pl,pm,first,second,counts,section),ref,size,counts)
    if suite=='tag':
        g=max(1,(15*n+64)//128)
        p=min(n-1,max(n-g,2*b+1))
        g=n-p
        e=min(max(1,(n+32)//64),p-2*b)
        low=(1<<p)-1
        assert g>0 and e>0
        # Dense lower block and upper-right zero preserve the upper g-space.
        L=matrix(n,rng,'same')[0]
        R=matrix(p,rng,'same')[0]
        R=[x|(rng.getrandbits(g)<<p) for x in R]+[x<<p for x in ([1] if g==1 else matrix(g,rng,'same')[0])]
        R=[lin(L,x) for x in R]
        k1,k2,G=rng.getrandbits(n)|1,rng.getrandbits(n)|1,rng.getrandbits(n)
        if n==64:
            k1,k2,G=0xbf58476d1ce4e5b9,0x94d049bb133111eb,0x9e3779b97f4a7c15
        x=rng.getrandbits(n)
        u=inverse_mixer(n,k1,k2)(x)
        target=lin(L,x)^lin(R,mix(u+G,n,k1,k2))
        if n<64:
            section=None
            ref=oracle(n,k1,k2,G,L,R,target,0,mask)
            size=N
        else:
            f=band(p,n)|band(12,23)
            section=mask^f,x&~f
            lt,rt=table(L),table(R)
            ref=[]
            for xs in domain(section[1],f):
                seeds=vinv(xs,n,k1,k2)
                ys,_=forward(seeds+U64(G),n,k1,k2)
                ref.extend(map(int,seeds[(vmul(xs,lt)^vmul(ys,rt))==U64(target)]))
            ref.sort()
            size=1<<f.bit_count()
        cnt=[0,0,0]
        compare('tag',reporter(n,k1,k2,G,L,R,target,p,p,low,low<<n,cnt,section,e),ref,size,cnt)
    if suite=='spectrum':
        s=n-a+d
        i=n-2*a
        for idx in range(4):
            prec=max(b,n-b-i-max(0,(3*n+64)//128)) if idx else n-b-i
            if idx==3:
                prec=b
            if idx==2:
                prec=s-i
                k1=1+(1<<prec)
            else:
                k1=1|((rng.getrandbits(n-prec)|1)<<prec)
            k2=rng.getrandbits(n)|1
            if n==64 and idx==2:
                k2=0x94d049bb133111eb
            G,base,free=paired_spectrum.chart(n,d,k1)
            left,right=matrix(n,rng,'split' if idx==1 else 'full')
            u=base|(rng.getrandbits(n)&free)
            target=lin(left,mix(u,n,k1,k2))^lin(right,mix(u+G,n,k1,k2))
            if idx==1 and n%3==0:
                target^=1
            ref=oracle(n,k1,k2,G,left,right,target,base,free)
            cnt=[0,0,0]
            compare('spectrum'+str(idx),paired_spectrum.report(n,d,k1,k2,G,base,free,left,right,target,cnt,prec),ref,1<<d,cnt)
    if suite=='folded':
        s0=n-a-b
        c=max(0,(d-(b-s0)+1)//2)
        free=band(0,c)|band(s0,s0+d-c)
        base=0
        G=mask-free
        p=n//2
        z=max(1,(16*n+32)//64)
        cut=p+z
        for idx in range(3):
            e2=(b,max(1,(25*n+32)//64),n-p)[idx]
            if idx==2:
                z=max(1,(18*n+32)//64)
                cut=p+z
            k1=1|(rng.getrandbits(n-p)<<p)
            k2=1|((rng.getrandbits(e2)|1)<<(n-e2))
            left,right=matrix(n,rng,'split' if idx else 'full')
            u=rng.getrandbits(n)&free
            target=lin(left,mix(u,n,k1,k2))^lin(right,mix(u+G,n,k1,k2))
            if idx and n%3==0:
                target^=1
            counts=[0,0,0]
            ref=oracle(n,k1,k2,G,left,right,target,base,free)
            compare('fold'+str(idx),recovered_fold.report(n,k1,k2,G,base,free,p,z,cut,left,right,target,counts),ref,1<<d,counts)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('suite',choices=('matrix','folded','spectrum','tag'))
    parser.add_argument('widths',type=int,nargs='*')
    args=parser.parse_args()
    for n in args.widths or [*range(12,25),64]:
        check(n,args.suite)
