import json,math,itertools,random
from collections import Counter,defaultdict
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from support import G
K1=0xbf58476d1ce4e5b9;K2=0x94d049bb133111eb
def mask(n):return (1<<n)-1
def xs(x,k):return x^(x>>k)
def chain(j,a):return sum(1<<i for i in range(j,-1,-a))
def event_count(n,required):
 dp=[1,0]
 for i in range(n):
  g=G>>i&1;nx=[0,0]
  for c,v in enumerate(dp):
   if i<n-1 and required>>i&1 and c!=g:continue
   for bit in (0,1):nx[(bit+g+c)//2]+=v
  dp=nx
 return sum(dp)
def census(n,h):
 a=(30*n+32)//64;cs=[chain(i,a) for i in range(n-h,n)]
 total=Fraction()
 for bits in range(1<<h):
  req=0
  for j,c in enumerate(cs):
   if bits>>j&1:req|=c
  total+=Fraction((-1)**bits.bit_count()*event_count(n,req),1<<bits.bit_count())
 assert total.denominator==1
 return int(total)
def guard(n,j,a):
 # Force carry before each affected nonterminal position using preceding fixed bits.
 d={}
 for i in range(j,-1,-a):
  if i==n-1:continue
  g=(G>>i)&1;k=i-1
  while k>=0 and (G>>k)&1!=g:d[k]=g;k-=1
  if k<0:
   if g:return None
  else:d[k]=g
 return d
def apply(rows,v):return sum(((r&v).bit_count()%2)<<i for i,r in enumerate(rows))
def put(x,sel):
 y=0
 while sel:
  b=sel&-sel;sel^=b
  if x&1:y|=b
  x>>=1
 return y
def context(n,h,v,b):
 r=n-h;e=r-b;hm=mask(h);m=mask(n);y=(K1*(v&mask(r)))&m;yl=y&mask(r)
 w0=xs(yl,b);d=(yl>>e)&hm
 base=K2*(w0^(d<<e))&m
 return (base>>e,d,y>>r),base&mask(e)
def high(n,h,b,ctx,q):
 C,d,c=ctx;Y=(K1*q+c)&mask(h)
 return (C+K2*((d^Y)+(Y<<b)))&mask(b+h)
def query_builder(n,h,rows):
 b=(27*n+32)//64;e=n-b-h
 @lru_cache(None)
 def table(l,r,d,active,fixed):
  ht=defaultdict(list)
  for subset in range(1<<active.bit_count()):
   q=fixed|put(subset,active)
   x=(high(n,h,b,l,q) | (high(n,h,b,r,q^d)<<n))<<e
   ht[apply(rows,x)].append(q)
  return ht
 return table
def groups(n,h,only=None):
 # Enumerate the addition carry trace without splitting the unconstrained raw bits.
 a=(30*n+32)//64;m=mask(n);chains=[chain(j,a) for j in range(n-h,n)]
 def dfs(i,c,forced,values):
  if i==n-1:
   active=sum(1<<j for j,cc in enumerate(chains) if not cc&forced)
   omit=active<<(n-h)
   free=m&~(forced|omit)
   for z in range(1<<free.bit_count()):yield values|put(z,free),active
   return
  g=(G>>i)&1
  if c==g:yield from dfs(i+1,c,forced,values)
  else:
   yield from dfs(i+1,0,forced|(1<<i),values)
   yield from dfs(i+1,1,forced|(1<<i),values|(1<<i))
 yield from dfs(0,0,0,0)
def test(n,h,rows,target):
 m=mask(n);a=(30*n+32)//64;b=(27*n+32)//64;e=n-b-h
 def F(u):
  v=xs(u&m,a);y=K1*v&m;return K2*xs(y,b)&m
 def syn(u):return apply(rows,F(u)|(F(u+G)<<n))
 table=query_builder(n,h,rows);answers=[];covered=0;groups_seen=0
 for u,active in groups(n,h):
  l=xs(u,a);r=xs((u+G)&m,a);q0=l>>(n-h);d=q0^(r>>(n-h))
  cl,xl=context(n,h,l,b);cr,xr=context(n,h,r,b)
  needed=target^apply(rows,xl|(xr<<n))
  for q in table(cl,cr,d,active,q0&~active).get(needed,()):
   z=u
   for i in range(h):
    if (q^q0)>>i&1:z^=chain(n-h+i,a)
   answers.append(z)
  covered+=1<<active.bit_count();groups_seen+=1
 assert covered==1<<n and groups_seen==census(n,h)
 brute=[i for i in range(1<<n) if syn(i)==target]
 assert sorted(answers)==brute
 return dict(n=n,h=h,target=target,groups=groups_seen,seeds=covered,answers=len(answers),distinct_tables=table.cache_info().misses)
def main():
 out={}
 out['prefix']=[]
 for n in (12,16,20,24,28,64):
  h=n//2-(27*n+32)//64;g=census(n,h)
  out['prefix'].append(dict(n=n,h=h,cosets=g,ratio=g/(1<<n),log2=math.log2(g)))
 out['native']=[]
 for h in range(1,11):
  c=census(64,h);out['native'].append(dict(h=h,cosets=c,ratio=c/2**64,log2=math.log2(c)))
 rng=random.Random(41406);out['solves']=[]
 for n,h in [(8,1),(9,2),(12,3),(16,3)]:
  dense=[rng.getrandbits(2*n) for _ in range(n)]
  # Identity in the left half supplies full rank, including with a singular right half.
  matrices=[dense,[1<<i|((rng.getrandbits(n-2))<<n) for i in range(n)]]
  for rows in matrices:out['solves'].append(test(n,h,rows,rng.getrandbits(n)))
 out['native_contexts']=0
 for h in (1,2,5,10):
  for _ in range(1024):
   v=rng.getrandbits(64);ctx,low=context(64,h,v,27);q=rng.getrandbits(h);z=(v&mask(64-h))|(q<<(64-h));y=K1*z&mask(64)
   assert K2*xs(y,27)&mask(64)==(high(64,h,27,ctx,q)<<(64-h-27))|low
   out['native_contexts']+=1
 Path('cosets.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':main()
