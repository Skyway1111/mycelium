import csv,json,math,random,itertools,subprocess
from pathlib import Path
from collections import Counter,defaultdict
from cosets import K1,K2,G,put,mask,groups,xs
from support import transitions
def flatten(n,k,w):
 a=(30*n+32)//64;b=(27*n+32)//64;f=(1<<n)-1
 def proj(u):
  u&=f;y=K1*xs(u,a)&f;x=xs(y,b);return (x if w else K2*x)&mask(k)
 return lambda u:proj(u)|(proj(u+G)<<k)
def replay_graph(path):
 m=json.load(open(path));d=m['dom'];o=json.load(open(str(path)[:-5]+'_order.json'))
 adj=[set() for _ in d]
 for fac in m['factors']:
  for v in fac:adj[v].update(fac);adj[v].discard(v)
 a=[s.copy() for s in adj];width=0
 for v in o['order']:
  s=a[v];width=max(width,sum(math.log2(d[i]) for i in s|{v}))
  for j in s:a[j].update(s);a[j].discard(j);a[j].discard(v)
 assert abs(width-o['operations_width'])<1e-7
 a=adj;live=set(range(len(d)));lb=0
 for v,u in o['minor_steps']:
  s=a[v];deg=len(s)
  if deg>lb:assert all(len(a[j])>=deg for j in live);lb=deg
  live.remove(v)
  if u>=0:
   assert u in s;a[u].update(s);a[u].difference_update({v,u})
   for j in s-{u}:a[j].discard(v);a[j].add(u)
  else:assert not s
 assert lb==o['lower'] and not live
 return dict(n=m['n'],mode=m['mode'],min_width=lb,certified_order=width)
def condition_k(v,k,a):
 dp={3:1}
 for i in range(k):
  nx=Counter();bit=v>>i&1
  for st,num in dp.items():
   for z,q in enumerate(transitions(st,G>>i&1,G>>(a+i)&1)):
    if q and z&1==bit:nx[q]+=num
  dp=nx
 return sum(dp.values())
def sections(path="sections64.csv"):
 data=defaultdict(list)
 for r in csv.DictReader(open(path)):
  w,l,h,t=(int(r[k]) for k in ('w','left','right','anchor'));X=int(r['occupied'])/(1<<int(r['keep']))
  cap=1
  k=0
  if w and l==h:
   while k<20 and all(l>>j&1 for j in range(k,64,27)):k+=1
  if k:
   ww=put(t,l);y=ww^(ww>>27)^(ww>>54);q=1<<k;v=pow(K1,-1,q)*y%q
   cap=condition_k(v,k,30)/q
  assert X<=cap;data[w,l,h].append((X,cap-X))
 out=[]
 for (w,l,h),arr in data.items():
  N=len(arr);C=1;k=0
  if w and l==h:
   while k<20 and all(l>>j&1 for j in range(k,64,27)):k+=1
  if k:
   from support import count
   C=count(k,G,G>>30,3)/(1<<(2*k))
  def lower(col):
   return math.exp((math.log(.025)+sum(math.log(a[col]) for a in arr))/N) if all(a[col] for a in arr) else 0
  out.append(dict(w=w,left=hex(l),right=hex(h),replicates=N,mean=sum(v for v,_ in arr)/N,CI95=[lower(0),C-lower(1)],cap=C))
 return out
def main():
 ps={}
 for n in (12,16):
  f=flatten(n,n//2,False);h=n//2-(27*n+32)//64
  actual={f(u) for u in range(1<<n)}
  emitted={f(u) for u,active in groups(n,h)}
  assert actual==emitted;ps[n]=len(actual)
 for n,w,l,r in [(12,0,0xc63,0xc63),(16,1,0xe3d,0xe3d),(20,0,0xff00,0xfff)]:
  line=f'{l} {r}\n';args=['./project',str(n)]
  assert subprocess.check_output(args+['verify',str(w)],input=line,text=True)==subprocess.check_output(args+['measure',str(w)],input=line,text=True)
 # Direct scalar inspection of a complete stratum with noncontiguous bit masks.
 n=16;l=0xc387;h=l;t=167;k=6;tag=1;m=(1<<n)-1
 a,b=8,7;bits=lambda x,s:sum((x>>j&1)<<i for i,j in enumerate(j for j in range(n) if s>>j&1))
 def w(x):x&=m;y=K1*xs(x,a)&m;return xs(y,b)
 z={bits(w(u+G),h)&63 for u in range(1<<n) if bits(w(u),l)==t and bits(w(u+G),h)>>k==tag}
 sec=subprocess.check_output(['./sections','16'],input=f'1 {l} {h} {t} {k} {tag}\n',text=True);assert len(z)==int(sec.split(',')[8])
 # The matrix has one nonzero block per distinct compatible syndrome.
 tropical={}
 for num in range(2,10):
  r=next(q for q in range(2,10) if math.comb(q,q//2)>=num)
  A=[set(c) for c in itertools.islice(itertools.combinations(range(r),r//2),num)]
  assert all(min((t not in s)+(t in z) for t in range(r))==int(i==j) for i,s in enumerate(A) for j,z in enumerate(A))
  tropical[num]=r
 rng=random.Random(714);large={}
 for n in (256,512):
  a,b=(30*n+32)//64,(27*n+32)//64;M=mask(n)
  def f(u):
   y=K1*xs(u&M,a)&M;return K2*xs(y,b)&M
  samples=[rng.getrandbits(n) for _ in range(4096)];large[n]=sum((f(u)^f(u+G))<1<<206 for u in samples)
 graphs=[replay_graph(p) for p in sorted(Path('.').glob('graph*.json')) if p.name.endswith(('chain.json','row.json'))]
 out=dict(prefix_sets=ps,graph_certificates=graphs,svd_slices=len(json.load(open('ranks.json'))),section16_occupied=len(z),tropical_diagonal=tropical,large_width_small_differences=large)
 Path('audit.json').write_text(json.dumps(out,indent=1)+'\n')
 Path('native_projections.json').write_text(json.dumps(sections(),indent=1)+'\n')
 if Path('native_holdout.csv').exists():Path('native_holdout.json').write_text(json.dumps(sections('native_holdout.csv'),indent=1)+'\n')
if __name__=='__main__':main()
