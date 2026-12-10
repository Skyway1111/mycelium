from fractions import Fraction as F
from collections import Counter
from pathlib import Path
from subprocess import run
from math import prod
import json

root=Path(__file__).resolve().parent
G=0x9e3779b97f4a7c15;K=0xbf58476d1ce4e5b9
def weights(n,k):
    m=1<<(n-k);b=(27*n+32)//64
    clear=m-1
    for j in (1,2):
        s=n-k-j*b
        clear &= ~(((1<<k)-1)<<s)
    words=[x for x in range(m) if (x&clear)==x]
    count=Counter()
    for x in words:
        for y in words:count[(pow(K,-1,m)*(x-y)-G)%m]+=1
    return m,count
def compare(n,k,qr,grid):
    m,counts=weights(n,k)
    def chance(d,q,r):
        u=min(q*d%m,(-q*d)%m)
        if not grid:return int(u<=r)
        h=1<<(max(r,1)-1).bit_length()
        if m//h<=2:return 1
        return F(max(0,min(h,2*h-u)),h)
    ans=F(sum(weight*prod(chance(d,q,r) for q,r in qr) for d,weight in counts.items()),counts.total())
    line=' '.join(map(str,(n,k,*sum((list(v) for v in qr),[]))))
    exe='cleargrid' if grid else 'clearcount'
    vals=list(map(int,run([str(root/exe),'test'],input=line,text=True,capture_output=True,check=True).stdout.split()))
    assert ans==(F(vals[-2],vals[-1]) if grid else F(vals[2],vals[3])),(ans, vals)
    return str(ans)
out=[]
for n,k,qr in ((12,1,[(3,11),(5,25),(4,60)]),(12,2,[(2,20),(7,13),(11,76)]),(16,2,[(17,90),(4,250),(5,400)])):
    out.append(dict(n=n,k=k,grid=compare(n,k,qr,True),leaves=compare(n,k,qr,False)))
print(json.dumps(out))

