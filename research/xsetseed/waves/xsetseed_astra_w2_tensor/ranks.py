import sys,math,random,json
from collections import Counter
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path('../xsetseed_astra_comb3').resolve()))
from contractions import automaton,labels,K2,inputs
def parity(rows,x):
 y=np.zeros_like(x)
 for i,v in enumerate(rows):y|=(np.bitwise_count(x&np.uint64(v)).astype(np.uint64)&1)<<i
 return y
def span(cols):
 p={}
 for v in cols:
  for i in sorted(p,reverse=True):
   if v>>i&1:v^=p[i]
  if v:p[v.bit_length()-1]=v
 return p
def spectral(n,seed):
 m=n//2;lo=(1<<m)-1;B,_,plant=inputs(n);a=(30*n+32)//64;b=(27*n+32)//64;mask=(1<<n)-1
 def F(u):
  u&=mask;y=0xbf58476d1ce4e5b9*(u^(u>>a))&mask;return K2*(y^(y>>b))&mask
 def apply(x):return sum(((x&v).bit_count()%2)<<i for i,v in enumerate(B))
 t=F(plant)^apply(F(plant+0x9e3779b97f4a7c15));H=[1<<i for i in range(m,n)]+[apply(1<<i) for i in range(m,n)]
 piv=span(H);rng=random.Random(seed)
 L=automaton(n,n<64)
 st=l=h=0;fixed=20 if n==64 else 0
 for i in range(fixed):
  options=[(j,q) for j,q in enumerate(L[i][st]) if q>=0];c,st=rng.choice(options);l|=(c&1)<<i;h|=(c>>1)<<i
 _,wl,wh=labels(L,fixed,m,st,l,h)
 xl=(wl*np.uint64(K2))&lo;xh=(wh*np.uint64(K2))&lo
 keys=xl^parity(B,xh)^np.uint64(t);res=keys.copy()
 for j,p in sorted(piv.items(),reverse=True):res^=((res>>j)&1)*np.uint64(p)
 valid=keys[res==0];uk,cnt=np.unique(valid,return_counts=True)
 mult=1<<(2*(n-m)-len(piv));hist=Counter(map(int,cnt*mult));mass=sum(x*c for x,c in hist.items())
 def erank(eps):
  want=math.ceil(mass*(1-eps**2)-1e-8);r=0
  for sq,c in sorted(hist.items(),reverse=True):
   if want<=sq*c:return r+(want+sq-1)//sq
   r+=c;want-=sq*c
  return r
 # Dense SVD of an induced set of complete rectangle blocks as a separate oracle.
 sz=len(uk) if n==12 else min(len(uk),160)
 c=cnt[:sz];R=np.repeat(np.arange(sz),c);C=np.repeat(np.arange(sz),mult)
 A=(R[:,None]==C[None,:]).astype(float)
 s=np.linalg.svd(A,compute_uv=False);expected=np.sort(np.sqrt(c*mult))[::-1]
 assert np.allclose(s[:sz],expected) and np.allclose(s[sz:],0)
 if n<=16:
  hbits=n-m;allq=np.arange(1<<(2*hbits),dtype=np.uint64)
  hk=((allq&((1<<hbits)-1))<<m)^parity(B,(allq>>hbits)<<m)
  check=Counter(map(int,hk));assert all(check[int(v)]==mult for v in uk)
 return dict(n=n,seed=seed,prefix=[l,h],restrict_rows=len(wl),nonzero_rows=len(valid),high_multiplicity=mult,rank=len(uk),squared_singular_values=hist,squared_Frobenius=mass,
             frob_ranks={str(e):erank(e) for e in [.01,.1,.3,.5]},dense_SVD_shape=list(A.shape),max_svd_error=float(np.max(np.abs(s[:sz]-expected))))
if __name__=='__main__':
 out=[spectral(n,seed) for n in [*range(12,21),64] for seed in (range(8) if n==64 else [0])]
 Path('ranks.json').write_text(json.dumps(out,indent=1)+'\n');print([(x['n'],x['rank'],x['squared_singular_values']) for x in out])
