"""Rational outward rounding, Hamming-cover rates and paired-language certificates."""
from collections import Counter
from fractions import Fraction as Q
from functools import cache
from itertools import product
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'xsetseed_astra_w4_ylang'))
from carry_bound import T,product_step

UNIT=1<<52
TERMS=14


@cache
def log_interval(x):
    assert isinstance(x,int) and x>=1
    def series(a,b):
        if a==0:return (0,0)
        power,den=a,b
        sm=0
        for j in range(TERMS):
            sm+=2*UNIT*power//((2*j+1)*den)
            power*=a*a; den*=b*b
        # z <= 1/3. Each retained term loses less than 1/UNIT.
        tail=(9*UNIT+4*(2*TERMS+1)*3**(2*TERMS+1)-1)//(4*(2*TERMS+1)*3**(2*TERMS+1))
        return sm, sm+TERMS+tail
    e=x.bit_length()-1
    L,H=series(x-(1<<e),x+(1<<e))
    base_lo,base_hi=series(1,3)
    return Q(e)+Q(L,base_hi),Q(e)+Q(H,base_lo)


def logq(x):
    x=Q(x); a,b=log_interval(x.numerator);c,d=log_interval(x.denominator)
    return a-d,b-c


def root(poly,lo,hi):
    lo,hi=Q(lo),Q(hi)
    assert poly(lo)<0<poly(hi)
    for _ in range(75):
        mid=(lo+hi)/2
        if poly(mid)>0:hi=mid
        else:lo=mid
    return lo,hi


def outward(a,b,digits=9):
    s=10**digits
    fmt=lambda z:('-' if z<0 else '')+f'{abs(z)//s}.{abs(z)%s:0{digits}d}'
    return fmt((a*s).__floor__())+'..'+fmt((b*s).__ceil__())


def blocks():
    for L in (12,13,16,20,24,32,48,64):
        table=[]
        for s in range(1,L-1):
            H=Q(L*(L-1),(L-s)*(L-s-1))
            lo,hi=logq(H)
            gain_lo=Q(s,4)-hi;gain_hi=Q(s,4)-lo
            # aligned d=floor((5/2)T/(L+s/4)); allows the whole inspected prefix
            d=Q(10,4*L+s)
            table.append((gain_lo*d,gain_hi*d,s,gain_lo,gain_hi))
        savings,better,s,lo,hi=max(table)
        print('aligned',L,s,outward(lo,hi),outward(Q(113,2)-better,Q(113,2)-savings))
    q=Q(1,4**12)
    loss=logq(Q(13,11))
    saving=q/13*(Q(1,4)-loss[1])
    assert saving>Q(4,10**11)
    print('random saving per 64 at least',outward(saving,saving,15))
    lower=upper=Q(0)
    for L in range(13,21):
        s=L-12
        weight=Q(9,8*4**(L-1))
        cost=logq(Q(L*(L-1),132))
        lower+=weight*(Q(s,4)-cost[1]);upper+=weight*(Q(s,4)-cost[0])
    assert lower>Q(17775,10**13)
    print('iid mixed run saving per 64 (probability limit)',outward(lower,upper,16))
    for name,poly,limits,rad in [('worst',lambda z:z**4-3*z**3-2*z-4,(3,4),1),
                                  ('alternating',lambda z:z**3-11*z**2+13*z-4,(9,10),2)]:
        lo,hi=root(poly,*limits); beta=logq(lo)[0]/rad,logq(hi)[1]/rad
        print(name,'paired entropy',outward(*beta),'balanced',outward(*(balanced(x) for x in beta)))


def balanced(beta):
    delta=2-beta
    return 64-(30+10*delta)/(4+delta)


def random_paired(B=7):
    # For each suffix of B stride columns, measure the min/max growth caused
    # by one new independent column, allowing any incoming prefix distribution.
    one=(0,)+(1,)*15
    lower,upper=Counter(),Counter()
    for digit in T:
        stack=[(0,one,product_step(one,digit))]
        while stack:
            j,den,num=stack.pop()
            if j==B:
                li=hi=1
                for i in range(2,16):
                    if num[i]*den[li]<num[li]*den[i]: li=i
                    if num[i]*den[hi]>num[hi]*den[i]: hi=i
                lower[Q(num[li],den[li])]+=1
                upper[Q(num[hi],den[hi])]+=1
            else:
                stack.extend((j+1,product_step(den,d),product_step(num,d)) for d in T)
    count=4**(B+1)
    assert sum(lower.values())==sum(upper.values())==count
    lo=sum(k*logq(r)[0] for r,k in lower.items())/count
    hi=sum(k*logq(r)[1] for r,k in upper.items())/count
    print('iid paired entropy, suffix',B,outward(lo,hi),'balanced',outward(balanced(lo),balanced(hi)))


def fast_random(B):
    import subprocess
    command=[str(Path(__file__).resolve().parent/'paired'),str(B)]
    data=subprocess.check_output(command,text=True)
    count=4**(B+1)
    low=high=Q(0)
    nlo=nhi=0
    for row in data.splitlines():
        i,l,h=map(int,row.split())
        lo,hi=logq(Q(i,1<<16))
        low+=l*lo;high+=h*hi;nlo+=l;nhi+=h
    assert nlo==nhi==count
    low/=count;high/=count
    print('iid paired entropy, quantized suffix',B,outward(low,high),'balanced',outward(balanced(low),balanced(high)))


if __name__=='__main__':
    blocks()
    if len(sys.argv)>1 and sys.argv[1]=='--fast':
        fast_random(int(sys.argv[2]))
    else:
        random_paired(int(sys.argv[1]) if len(sys.argv)>1 else 7)
