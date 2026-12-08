from common import *
from collections import defaultdict
from fractions import Fraction
import math
def census(n,k):
    a=(30*n+32)//64;b=(27*n+32)//64
    start=min(n,k+b);h=n-start
    at=[[] for i in range(n)]
    for j in range(start,n):
        for i in range(j,-1,-a):
            if i!=n-1:at[i].append(j-start)
    # The live mask marks inverse-shift directions still neutral in the current carry prefix.
    dp={(0,(1<<h)-1):1}
    for i in range(n):
        nd=defaultdict(int); g=(G>>i)&1
        kill=sum(1<<j for j in at[i])
        for (c,live),w in dp.items():
            if c!=g:live&=~kill
            for v in range(2):nd[((g+c+v)//2,live)]+=w
        dp=nd
    hist=[0]*(h+1)
    for (_,mask),v in dp.items():hist[mask.bit_count()]+=v
    assert sum(hist)==1<<n
    groups=[v>>j for j,v in enumerate(hist)]
    assert all(v==(g<<j) for j,(v,g) in enumerate(zip(hist,groups)))
    return groups
def run():
    rows=[]
    for n in list(range(12,25))+[64]:
        for k in range((n+1)//2-1,n-(27*n+32)//64+1):
            groups=census(n,k); cols=INST[n]['B_columns']
            hidden=[1<<j for j in range(k,n)]+cols[k:]
            rk=len(span(hidden)); delta=len(hidden)-rk; r=n-rk
            R=sum(groups); best=sum(c*(1<<min(h,delta)) for h,c in enumerate(groups))
            exp=Fraction(sum(c*(1<<min(h,delta)) for h,c in enumerate(groups)),1<<r)
            rows.append(dict(n=n,k=k,histogram=groups,buckets=R,delta=delta,r=r,
                worst_final_checks=best,mean_final_checks=str(exp),log_buckets=math.log2(R),
                log_mean_total=math.log2(R+exp)))
    dump('groups.jsonl',rows)
if __name__=='__main__':run()
