"""Physical checks for streamed four-list carry leaves and the mixed modular join."""
import argparse
from itertools import product
from random import Random
from adaptive import band, lin, mix, shifts, translation, unmix
from audit import matrix
from chain import chain, instance
from four import four_join
from verify import oracle


def check_streams():
    R=Random(0x18C4);examined=0
    for i in range(100):
        modulus=(1,3,8,11)[i%4]
        quarters=[[(R.randrange(1 << (i%4)),R.randrange(modulus),j << (4*k),R.getrandbits(4))
                   for j in range(1+R.randrange(8))] for k in range(4)]
        target_key=R.randrange(1 << (i%4));residue=R.randrange(modulus)
        got=sorted(four_join(quarters,target_key,residue,modulus,[0]*3))
        ref=[]
        for a,b,c,d in product(*quarters):
            examined+=1
            if a[0]^b[0]^c[0]^d[0]==target_key and (a[1]+b[1]+c[1]+d[1])%modulus==residue:
                ref.append((a[2]^b[2]^c[2]^d[2],a[3]^b[3]^c[3]^d[3]))
        assert got==sorted(ref)
    return examined


def test(n):
    R=Random(0x18004+n);N=1 << n;mask=N-1;a,b=shifts(n)
    for case in range(2):
        left,right=matrix(n,R,'full' if case==0 else 'split')
        k1,k2=R.getrandbits(n)|1,R.getrandbits(n)|1
        counts=[0]*3
        if case==0:
            start,width=(0,n) if n<64 else (8,18)
            free=band(start,start+width)
            xl=R.getrandbits(n);base=xl&~free
            D=sum(1 << j for j in range(start,n,2))
            u=unmix(xl,n,k1,k2);xh=(xl+D)&mask
            G=(unmix(xh,n,k1,k2)-u)&mask
            target=lin(left,xl)^lin(right,xh)
            ref=oracle(n,k1,k2,G,left,right,target,base,free,D,n==64)
            # Use a lower planning rank on the native section to exercise multiple depths.
            ans=(unmix(x,n,k1,k2) for x in translation(n,left,right,target,D,start,width,
                 [(base%(1 << start),base>>(start+width))],width,counts,four=True)
                 if mix(unmix(x,n,k1,k2)+G,n,k1,k2)==(x+D)&mask)
            volume=1 << width
        else:
            d=round(.313983468*n);s=n-a+d;q=s-b
            p=max(q,min(n-b,n-q,round(30*n/64)))
            p+=max(0,s+1-p-q,2-(p+q-(n-b)))
            k2=1+((R.getrandbits(n-p)|1) << p)
            G,base,free=instance(n,d,k1,R.getrandbits(n),R.getrandbits(n))
            u=base|(R.getrandbits(n)&free)
            target=lin(left,mix(u,n,k1,k2))^lin(right,mix(u+G,n,k1,k2))
            if n%2:target^=1
            ref=oracle(n,k1,k2,G,left,right,target,base,free)
            if n==64:
                fixed=mix(u,n,k1,k2)&255
                ref=[v for v in ref if mix(v,n,k1,k2)&255==fixed]
                left=[c^((1 << (n+j)) if j<8 else 0) for j,c in enumerate(left)]
                target^=fixed << n
            ans=chain(n,d,p,k1,k2,G,base,free,left,right,target,counts,min(4,n-p-q),four=True)
            volume=1 << d
        hits=sorted(ans);assert hits==ref,(n,case,hits[:3],ref[:3])
        print(n,case,volume,*counts,len(hits),sep=',',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('widths',nargs='*',type=int)
    args=ap.parse_args();print('four-quarter-products',check_streams(),sep=',',flush=True)
    for n in args.widths or [*range(12,25),64]:test(n)
