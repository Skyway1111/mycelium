"""Exact histogram and rational operator-norm certificate for the refined traces."""
import csv
from collections import Counter
from fractions import Fraction as Q
from itertools import product
import math
import sys
from census import parameters


def refined(n,a,g):
    r=n-2*a
    assert 0<=r<=a
    total=Counter()
    lanes=2+int(r>0)
    for starts in range(0,1<<lanes,2):
        state=Counter({(starts,0):1})
        for j in range(a):
            size=2+int(j<r)
            glimb=sum(((g>>(j+a*i))&1)<<i for i in range(size))
            new=Counter()
            for (incoming,d),number in state.items():
                free=((1<<size)-1) ^ ((incoming^glimb)&((1<<size)-1))
                pin=int(bool(free&(free>>1)))
                for out in range(1<<size):
                    if not (out^glimb)&free:
                        new[out,d+free.bit_count()-pin]+=number<<pin
            state=new
        for (out,d),count in state.items():
            if ((out^(starts>>1)) & ((1<<(lanes-1))-1))==0:
                total[d]+=count
    assert sum(k*(1<<d) for d,k in total.items())==1<<n
    return total


def root_upper(t):
    power=t.denominator
    scale=10**6
    k=math.ceil(2**float(t)*scale)
    assert k**power >= (1<<t.numerator)*scale**power
    return Q(k,scale)


def certificate(theta,weights,radius):
    N=len(weights)
    q,t=root_upper(theta),root_upper(1-theta)
    # Using an unnormalized Walsh matrix cancels its scalar in the norm test.
    W=[[(-1)**((i&j).bit_count()%2) for j in range(N)] for i in range(N)]
    H=[[sum(W[k][i]*W[k][j]*v*v for k,v in enumerate(weights)) for j in range(N)] for i in range(N)]
    T=[]
    for c in range(N):
        f=(N-1)^c
        value=q**f.bit_count()*t**bool(f&(f>>1))
        T.append([value if not f&j else 0 for j in range(N)])
    A=[[radius**2*H[i][j]-sum(T[k][i]*H[k][l]*T[l][j] for k,l in product(range(N),repeat=2))
        for j in range(N)] for i in range(N)]
    for i in range(N):
        pivot=A[i][i]
        assert pivot>0
        for j in range(i+1,N):
            for k in range(i+1,N):
                A[j][k]-=A[j][i]*A[i][k]/pivot


def checks():
    sets=[
        (Q(1,2),[[1000,2570,2570,989],[1000,2032,3899,1524,1989,1432,1607,915]],[3329,6132]),
        (Q(111,200),[[1000,2765,2764,1048],[1000,2186,4161,1658,2102,1579,1735,1067]],[3394,6311])]
    for theta,weights,radii in sets:
        for diag,rho in zip(weights,radii):
            certificate(theta,[Q(w,1000) for w in diag],Q(rho,1000))
        # Even the comparison to 56.5 is exact.
        a,b=(Q(v,1000) for v in radii)
        assert (a**26*b**4)**2<2**113
        print(theta,26*math.log2(a)+4*math.log2(b))
    for n in range(4,13):
        for family in ('alt','prod'):
            a,b,g=parameters(n,family)
            seen={}
            for u in range(1<<n):
                mask=(1<<n)-1
                B=(u^(u+g))&mask
                free=B^mask
                middle=((1<<a)-1)<<a
                pins=free&((free<<a)|(free>>a))&middle
                child=(B,u&B,pins&u)
                seen[child]=(free^pins).bit_count()
            assert refined(n,a,g)==Counter(seen.values())
    # Cross-check every two-stride full-domain list build against the independent transfer.
    with open("solver.csv", newline="") as f:
        for row in csv.DictReader(f):
            if row["method"]!="refined" or row["case"] not in ("0","1"):
                continue
            n=int(row["n"])
            a,_,g=parameters(n,"prod" if row["case"]=="0" else "alt")
            histogram=refined(n,a,g)
            assert sum(histogram.values())==int(row["cells"])
            volume=sum(c*((1<<(d//2))+(1<<((d+1)//2))) for d,c in histogram.items())
            assert volume==int(row["offsets"])
    print("rational positivity, exact threshold and direct refined traces passed")


if __name__=='__main__':
    if sys.argv[1:] == ['check']:
        checks()
    else:
        out=csv.writer(sys.stdout,lineterminator='\n')
        out.writerow(['n','stride','refined_d','cells'])
        for n in [*range(12,25),64]:
            for family in ('prod','alt'):
                a,b,g=parameters(n,family)
                for d,count in sorted(refined(n,a,g).items()):
                    out.writerow([n,family,d,count])
