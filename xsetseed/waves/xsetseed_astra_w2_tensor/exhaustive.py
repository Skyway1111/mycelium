import json
from functools import reduce
from operator import xor
from pathlib import Path
from cosets import *
def graph(n):
 m=json.load(open(f'graph{n}_row.json'));N=1<<n;all=(1<<N)-1
 vals=[]
 for i in range(n):
  r=1<<i;ones=(1<<r)-1;vals.append((all//((1<<(2*r))-1))*(ones<<r))
 for kind,ins,j,extra in m['gates']:
  ev=[vals[i] for i in ins]
  if kind in ('xor','parity'):v=reduce(xor,ev)^(all if extra else 0)
  elif kind=='or':v=ev[0]|ev[1]
  elif kind=='carry':v=ev[0]&ev[1] if len(ev)==2 else (ev[0]&ev[1])|(ev[0]&ev[2])|(ev[1]&ev[2])
  elif kind=='borrow':
   l,r=ev[:2];borrow=ev[2] if len(ev)>2 else 0;v=((all^l)&(r|borrow))|(r&borrow)
  else:
   prev=ev[0] if len(ev)==2 else {0:all};sel=ev[-1];v={}
   for st,bits in prev.items():
    l,r=extra[st];v[l]=v.get(l,0)|(bits&(all^sel));v[r]=v.get(r,0)|(bits&sel)
  vals.append(v)
 ans=all
 for j,p in m['required']:
  if isinstance(vals[j],dict):assert vals[j][p]==all
  else:ans&=vals[j]^(all if not p else 0)
 d=json.load(open(f'../xsetseed_astra_way2/input{n}.json'));rows=list(map(lambda x:int(x,16),d['rows']));a=(30*n+32)//64;b=(27*n+32)//64
 def F(u):
  y=K1*xs(u&mask(n),a)&mask(n);return K2*xs(y,b)&mask(n)
 def two(u):return F(u)|(F(u+G)<<n)
 ref=two(int(d['planted'],16))
 brute=[i for i in range(N) if allzero(rows,two(i)^ref)];assert sum(1<<i for i in brute)==ans
 return dict(n=n,assignments=N,answers=brute)
def allzero(rows,x):return not any((v&x).bit_count()%2 for v in rows)
def check(n,h):
 a=(30*n+32)//64;seen=bytearray(1<<n);m=mask(n)
 for u,act in groups(n,h):
  dif=xs(u,a)^xs((u+G)&m,a)
  for z in range(1<<act.bit_count()):
   b=put(z,act);uu=u
   for i in range(h):
    if b>>i&1:uu^=chain(n-h+i,a)
   assert not seen[uu] and ((xs(uu,a)^xs((uu+G)&m,a))==dif)
   seen[uu]=1
 assert min(seen)==1
 return dict(n=n,h=h,seeds=len(seen))
if __name__=='__main__':
 Path('exhaustive.json').write_text(json.dumps(dict(graphs=[graph(n) for n in (12,16)],partitions=[check(n,h) for n in (8,12,16) for h in (1,2,3)]),indent=1)+'\n')
