"""Paired chains with independently arbitrary bottom and top final-multiplier bits."""
import argparse
from random import Random
from adaptive import inverse_mixer, lin, mix, shifts
from chain import increment, instance, product_join
from audit import matrix
from verify import oracle


def unit_parts(n,at,width,step,complement=False):
    both=1|(1 << n)
    for k,x,y,co in increment(width,step):
        if complement:x^=(1 << width)-1
        yield ((x | (y << n)) << at),[both << j for j in range(at+k,at+width)],co


def uncertain(n,start,end):
    return [1 << j for j in range(start,end)]+[1 << (n+j) for j in range(start,end)]


def short_run(n,start,end,eta,opposite):
    cut=min(end,start+eta)
    size=end-cut
    choices={eps%(1 << size):eps for eps in (1,-1,0)}
    for eps in choices.values():
        for origin,dirs,_ in unit_parts(n,cut,size,eps,opposite):
            yield origin,uncertain(n,start,cut)+dirs


def two_ends(n,d,p,eta,k1,k2,G,base,free,left,right,target,counts):
    a,b=shifts(n)
    s=n-a+d;m=n-s;q=s-b;v=q+m+eta;H=p+q
    N=1 << n;both=N|1;k=k2%(1 << p)
    assert 0<k<(1 << eta) and q<=p<=q+m and v<=s and s+eta<=H<=n
    invert=inverse_mixer(n,k1,k2)
    exterior=uncertain(n,p,v)+uncertain(n,H,n)+uncertain(n,s,s+eta)
    exterior += [both << i for i in range(q)]
    for L in range(1,m+1):
        cut=min(q+L,p)
        for o1,d1 in short_run(n,q,cut,eta,True):
            for o2,d2 in short_run(n,cut,p,eta,False):
                for eps in (-1,0,1):
                    for o3,d3,_ in unit_parts(n,v,s-v,eps):
                        for hi in range(1+int(H>s+eta)):
                            for o4,d4,_ in unit_parts(n,s+eta,H-s-eta,hi):
                                counts[0]+=1
                                for xl,xh in product_join(n,left,right,target,o1^o2^o3^o4,
                                        exterior+d1+d2+d3+d4,[],1,0,counts):
                                    u=invert(xl)
                                    if u&~free!=base or mix(u+G,n,k1,k2)!=xh:continue
                                    y=k1*(u^(u>>a))%N
                                    if ((y^((y+(1 << s))%N)) >> s).bit_length()!=L:continue
                                    w=y^(y>>b)
                                    digit=(1 << L)-1-2*((w>>q)% (1 << L))
                                    if ((xl% (1 << v))+(k*digit << q)) >> v != eps:continue
                                    yield u


def test(n):
    R=Random(0xC0FF18+n);a,b=shifts(n);d=round(.313983468*n)
    s=n-a+d;q=s-b
    for mode in range(2):
        # Small widths can fit a single top bit between s and H; exercise k=3 or 5 whenever possible.
        p=max(q,min(n-b,n-q,round(31.75*n/64)))
        eta=min(2+mode,s-(n-b),p+q-s)
        if eta<1:
            p=min(n-b,n-q,p+1);eta=min(2+mode,s-(n-b),p+q-s)
        assert eta>=1,(n,p,eta)
        k=(1 << (eta-1))|1
        k1=R.getrandbits(n)|1;k2=k+((R.getrandbits(n-p)|1) << p)
        G,base,free=instance(n,d,k1,R.getrandbits(n),R.getrandbits(n))
        left,right=matrix(n,R,'full' if mode else 'split')
        u=base|(R.getrandbits(n)&free)
        target=lin(left,mix(u,n,k1,k2))^lin(right,mix(u+G,n,k1,k2))
        if mode==0 and n%2:target^=1
        ref=oracle(n,k1,k2,G,left,right,target,base,free)
        if n==64:
            fixed=mix(u,n,k1,k2)&255
            ref=[seed for seed in ref if mix(seed,n,k1,k2)&255==fixed]
            left=[v^((1 << (n+j)) if j<8 else 0) for j,v in enumerate(left)]
            target ^= fixed << n
        counts=[0]*3
        ans=sorted(two_ends(n,d,p,eta,k1,k2,G,base,free,left,right,target,counts))
        assert ans==ref,(n,mode,ans[:4],ref[:4])
        print(n,mode,eta,k,1 << d,*counts,len(ref),sep=',',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('widths',nargs='*',type=int)
    for n in ap.parse_args().widths or [*range(12,25),64]:test(n)
