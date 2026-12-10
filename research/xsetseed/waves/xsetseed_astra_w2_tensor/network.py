import collections,heapq,itertools,json,math,random,sys
from pathlib import Path
from support import G
K1=0xbf58476d1ce4e5b9
K2=0x94d049bb133111eb
def basis(rows):
 p={}
 for x in rows:
  while x:
   j=x.bit_length()-1
   if j not in p:p[j]=x;break
   x^=p[j]
 return p
def sparse(n,rows):
 if n==64:
  s=[int(v,16) for v in json.load(open('../xsetseed_astra_way2/light_basis64.json'))]
 else:
  rng=random.Random(440+n);pool=set(rows)
  if n<=16:
   v=0
   for i in range(1,1<<n):v^=rows[(i&-i).bit_length()-1];pool.add(v)
  else:
   for _ in range(45000):
    q=rng.getrandbits(n);pool.add(combine(rows,q))
  s=[];p={}
  for x in sorted(pool,key=lambda x:(x.bit_count(),x)):
   v=x
   while v and v.bit_length() in p:v^=p[v.bit_length()]
   if v:p[v.bit_length()]=v;s.append(x)
   if len(s)==n:break
 assert len(basis(s))==len(basis(s+rows))==n
 return s
def combine(rows,q):
 v=0
 while q:
  l=q&-q;v^=rows[l.bit_length()-1];q^=l
 return v
def diagram(n,a):
 if n==64:return json.load(open('../xsetseed_astra_comb4/diagram36.json'))
 k=n-a+2;mask=(1<<n)-1
 # Vectorized exhaustive construction for reduced widths, chunked at 2^17.
 import numpy as np
 hit=np.zeros(1<<k,dtype=np.uint8)
 for start in range(0,1<<n,1<<17):
  x=np.arange(start,min(start+(1<<17),1<<n),dtype=np.uint32);y=(x+np.uint32(G&mask))&mask
  hit[((y^(y>>a))-(x^(x>>a)))&((1<<k)-1)]=1
 root=hit.tolist();nodes=[None,None];cache={}
 for i in range(k):
  nxt=[]
  for l,r in zip(root[::2],root[1::2]):
   if l==r:nxt.append(l);continue
   key=(i,l,r)
   if key not in cache:cache[key]=len(nodes);nodes.append(key)
   nxt.append(cache[key])
  root=nxt
 return dict(nodes=nodes,root=root[0],width=k)
class Graph:
 def __init__(self):
  self.dom=[];self.f=[];self.gates=[]
 def var(self,d=2):
  self.dom.append(d);return len(self.dom)-1
 def gate(self,kind,ins,extra=None,dom=2):
  out=self.var(dom);self.f.append(list(dict.fromkeys([*ins,out])));self.gates.append((kind,ins,out,extra));return out
 def add(self,vals,wantcarry=True):
  if len(vals)==1:return vals[0],None
  s=self.gate('xor',vals)
  c=self.gate('carry',vals) if wantcarry else None
  return s,c
def build(n,mode):
 path=Path(f'../xsetseed_astra_way2/input{n}.json')
 if path.exists():data=json.load(open(path));rows=[int(x,16) for x in data['rows']]
 else:
  rng=random.Random(491103+n)
  def half():
   while True:
    v=[rng.getrandbits(n) for _ in range(n)]
    if len(basis(v))==n:return v
  rows=[l|(r<<n) for l,r in zip(half(),half())];data={'planted':hex(rng.getrandbits(n))}

 S=sparse(n,rows);a=(30*n+32)//64;b=(27*n+32)//64
 f=Graph();u=[f.var() for _ in range(n)]
 def shift(x,s):return [f.gate('xor',[x[i],x[i+s]]) if i+s<n else x[i] for i in range(n)]
 def product(x,K):
  cols=[collections.deque(x[i-j] for j in range(i+1) if K>>j&1) for i in range(n)]
  out=[]
  for i,col in enumerate(cols):
   while len(col)>1:
    vals=[col.popleft() for _ in range(min(3,len(col)))];s,c=f.add(vals,i+1<n);col.append(s)
    if c is not None:cols[i+1].append(c)
   out.append(col[0])
  return out
 def addG(x):
  carry=None;out=[]
  for i,bit in enumerate(x):
   ins=[bit]+([] if carry is None else [carry]);g=G>>i&1
   out.append(f.gate('parity',ins,g) if len(ins)>1 or g else bit)
   if i<n-1 and g:carry=f.gate('or',ins) if len(ins)>1 else bit
   elif i<n-1 and carry is not None:carry=f.gate('carry',ins)
  return out
 v=[shift(raw,a) for raw in (u,addG(u))]
 x=[product(shift(product(z,K1),b),K2) for z in v]
 D=diagram(n,a);nodes=D['nodes'];borrow=None;ds=[]
 for i in range(D['width']):
  ins=[v[1][i],v[0][i]]+([] if borrow is None else [borrow])
  ds.append(f.gate('xor',ins));borrow=f.gate('borrow',ins) if i+1<D['width'] else None
 active=[D['root']];sv=None
 for i in reversed(range(len(ds))):
  pairs=[nodes[j][1:] if j>1 and nodes[j][0]==i else [j,j] for j in active]
  active=sorted(set(itertools.chain.from_iterable(pairs)));ix={j:k for k,j in enumerate(active)}
  lut=[[ix[a],ix[b]] for a,b in pairs]
  ins=([sv] if sv is not None else [])+[ds[i]];sv=f.gate('bdd',ins,lut,len(active))
 assert active==[0,1];f.f.append([sv])
 pv=int(data['planted'],16)
 def val(raw):
  mask=(1<<n)-1;raw&=mask;y=K1*(raw^(raw>>a))&mask;return K2*(y^(y>>b))&mask
 z=val(pv)|(val(pv+G)<<n)
 obs=[]
 for row in S:
  ins=[(x[0]+x[1])[i] for i in range(2*n) if row>>i&1]
  if mode=='chain':
   while len(ins)>2:ins=[f.gate('xor',ins[:2])]+ins[2:]
  v0=f.gate('parity',ins,(row&z).bit_count()%2);f.f.append([v0]);obs.append(v0)
 # Confirm the deterministic tensors, physical coupling, and observations together.
 rng=random.Random(976);tests=[pv,0,(1<<n)-1]+[rng.getrandbits(n) for _ in range(25)]
 for raw in tests:
  values=[raw>>i&1 for i in range(n)]
  for kind,ins,out,extra in f.gates:
   t=[values[i] for i in ins];sm=sum(t)
   if kind in ('xor','parity'):q=(sm&1)^(extra or 0)
   elif kind=='or':q=int(any(t))
   elif kind=='carry':q=sm//2
   elif kind=='borrow':q=int(t[0]<sum(t[1:]))
   else:q=extra[t[0] if len(t)==2 else 0][t[-1]]
   assert out==len(values);values.append(q)
  pair=sum(values[v]<<i for i,v in enumerate(x[0]+x[1]));actual=val(raw)|(val(raw+G)<<n)
  assert pair==actual and values[sv]==1 and all(values[v]==((pair^z)&s).bit_count()%2 for v,s in zip(obs,S))
 return dict(n=n,mode=mode,dom=f.dom,factors=f.f,gates=f.gates,required=[[sv,1],*[[i,0] for i in obs]],rows=[hex(i) for i in S],dense_rows=[hex(i) for i in rows],planted=data['planted'],bdd_nodes=len(nodes)-2,checks=len(tests))
def adjacency(model):
 A=[0]*len(model['dom'])
 for fac in model['factors']:
  bits=sum(1<<x for x in fac)
  for x in fac:A[x]|=bits^(1<<x)
 return A
def members(bits):
 while bits:
  low=bits&-bits;yield low.bit_length()-1;bits^=low
def order(model,seed,mode):
 A=adjacency(model);N=len(A);rng=random.Random(seed)
 weights=[math.log2(d) for d in model['dom']];exceptions=[(i,w-1) for i,w in enumerate(weights) if w!=1]
 def size(s):return s.bit_count()+sum(dw for j,dw in exceptions if s>>j&1)
 jitter=[rng.random() for _ in A];heap=[(size(s)+jitter[j],j) for j,s in enumerate(A)];heapq.heapify(heap)
 used=[False]*N;path=[];peak=0;peakspace=0
 while len(path)<N:
  choices=[]
  while heap and len(choices)<(5 if mode=='fill' else 1):
   d,v=heapq.heappop(heap)
   if used[v] or abs(d-size(A[v])-jitter[v])>1e-7:continue
   if any(j==v for _,j in choices):continue
   choices.append((d,v))
  if mode=='fill':
   def key(obj):
    d,v=obj;s=A[v]
    return sum((s&~A[j]).bit_count()-1 for j in members(s)),d
   chosen=min(choices,key=key)
  else:chosen=choices[0]
  for item in choices:
   if item!=chosen:heapq.heappush(heap,item)
  _,v=chosen;s=A[v];used[v]=True;path.append(v);peak=max(peak,size(s)+weights[v]);peakspace=max(peakspace,size(s))
  for j in members(s):
   A[j]=(A[j]|s)&~((1<<j)|(1<<v));heapq.heappush(heap,(size(A[j])+jitter[j],j))
  if len(heap)>7*N:heap=[(size(A[j])+jitter[j],j) for j in range(N) if not used[j]];heapq.heapify(heap)
 return dict(seed=seed,algorithm=mode,operations_width=peak,table_width=peakspace,order=path)
def minor(model):
 A=adjacency(model);active=set(range(len(A)));steps=[];lb=0
 while active:
  v=min(active,key=lambda i:(A[i].bit_count(),i));s=A[v];lb=max(lb,s.bit_count());active.remove(v)
  if s:
   u=min(members(s),key=lambda i:((s&A[i]).bit_count(),i))
   A[u]=(A[u]|s)&~((1<<u)|(1<<v))
   for j in members(s&~(1<<u)):A[j]=(A[j]&~(1<<v))|(1<<u)
   steps.append([v,u])
  else:steps.append([v,-1])
  A[v]=0
 return dict(lower=lb,minor_steps=steps)
if __name__=='__main__':
 n=int(sys.argv[1]);mode=sys.argv[2];m=build(n,mode);base=f'graph{n}_{mode}'
 Path(base+'.json').write_text(json.dumps(m,separators=(',',':')))
 lower=minor(m);best=None
 for i,algo in enumerate(['degree','fill','degree','fill']):
  v=order(m,931+i,algo)
  if best is None or v['operations_width']<best['operations_width']:best=v
  Path(base+'_order.json').write_text(json.dumps(dict(**lower,**best),separators=(',',':')))
  print(n,mode,len(m['dom']),lower['lower'],algo,v['operations_width'],flush=True)
