"""Certified linear boundary searches on two extra y bits per side."""
from collections import Counter
from functools import cache
from itertools import combinations
from math import log2
from pathlib import Path
from bands import Bands
import json
def histogram(n,l,r,e=2,fixed=0,value=0):
    b=Bands(n,l+e,r+e,fixed,value);L=b.lanes
    hidden=[]
    for j in range(b.a):
        shifts=[]
        for i in range(e):
            if (l+i)%b.a==j:shifts.append(((l+i)//b.a,i))
            if (r+i)%b.a==j:shifts.append(((r+i)//b.a+L,i+e))
        hidden.append(shifts)
    cur={((0,b.start),):1}
    for j,hs in enumerate(hidden):
        nxt=Counter();bits=sum(1<<i for i,_ in hs)
        for state,mass in cur.items():
            by={}
            for old,st in state:
                for out,after in b.step(j,st):
                    col=old|sum(((out>>i)&1)<<k for i,k in hs)
                    row=by.setdefault(out&~bits,{})
                    row[col]=row.get(col,0)|after
            for dest in by.values():nxt[tuple(sorted(dest.items()))]+=mass
        cur=nxt
    res=Counter()
    for state,num in cur.items():
        T=tuple(i for i,s in state if s&b.final)
        if T:res[T]+=num
    b.clear();return res
def maps(t):
    seen=set()
    for basis in combinations(range(1,16),t):
        span={0}
        for row in basis:span.update(k^row for k in list(span))
        key=tuple(sorted(span))
        if len(key)!=1<<t or key in seen:continue
        seen.add(key);yield basis
def bound(H,rows):
    # Translation of 2-bit digits acts affinely, with just two possible linear parts.
    tags=[[sum(((((x ^ ((x&1)*s) ^ ((x&4)*v))&row).bit_count()&1)<<i) for i,row in enumerate(rows))
          for x in range(16)] for s in (0,2) for v in (0,2)]
    return sum(num*max(len({a[x] for x in T}) for a in tags) for T,num in H.items())
if __name__=='__main__':
    out=[]
    for n in (12,16,20,24,28,64):
        for t in (1,2,3):
            for l in range(1,(n-t)//2+1):
                r=n-t-l
                if r+2>n:continue
                H=histogram(n,l,r)
                best=min((bound(H,rows),rows) for rows in maps(t))
                out.append(dict(n=n,l=l,r=r,rank=t,upper=best[0],rows=best[1],log2=log2(best[0])))
        print(min((v for v in out if v['n']==n),key=lambda v:v['upper']),flush=True)
    Path('tail.json').write_text(json.dumps(out,indent=1)+'\n')
