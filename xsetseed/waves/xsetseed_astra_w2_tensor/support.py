from collections import Counter
from functools import cache
from itertools import product
import json
G=0x9e3779b97f4a7c15
@cache
def transitions(states,g,h):
 out=[0]*4
 for c,d in product(range(2),repeat=2):
  if not states>>(2*c+d)&1:continue
  for x,y in product(range(2),repeat=2):
   z=x^y;zz=z^g^h^c^d
   cc=(x+g+c)//2;dd=(y+h+d)//2
   out[z+2*zz]|=1<<(2*cc+dd)
 return out
def count(k,g,h,states, gap=None):
 dp={states:1}
 for i in range(k):
  nx=Counter()
  for st,num in dp.items():
   for q in transitions(st,g>>i&1,h>>i&1):
    if q:nx[q]+=num
  dp=nx
 return sum(dp.values())
def brute(n,k):
 a=(30*n+32)//64;lo=(1<<k)-1
 def v(u):u&=(1<<n)-1;return (u^(u>>a))&lo
 return len({(v(u),v(u+G)) for u in range(1<<n)})
def record(n):
 a,b=(30*n+32)//64,(27*n+32)//64
 m=n//2;digits=sorted(range(n),key=lambda j:(j%b,j))[:m]
 k=next(i for i in range(n) if not set(range(i,n,b)).issubset(digits))
 # Carries into bit a depend on lower bits. If both carry-ins can be chosen independently
 # of the low k bits, the scalar addition realizes this relaxed language exactly.
 gap=a-k; gmid=(G>>k)&((1<<gap)-1); independent=0<gmid<(1<<gap)-1
 z=count(k,G,G>>a,3)
 if n<=20: assert brute(n,k)<=z and (not independent or brute(n,k)==z)
 return dict(n=n,a=a,b=b,k=k,mask=hex(sum(1<<i for i in digits)),words=z,free=n-2*k,bound=z<<(n-2*k),exact_low=independent)
if __name__=='__main__':
 out=[record(n) for n in (12,16,20,24,28,64)]
 for d in out:print(d)
 # Uniform upper bound allowing every incoming carry pair.
 for k in range(1,6):
  mx=max(count(k,g,h,15) for g in range(1<<k) for h in range(1<<k));print(k,mx,4**k)
 open('closure.json','w').write(json.dumps(out,indent=1)+'\n')
