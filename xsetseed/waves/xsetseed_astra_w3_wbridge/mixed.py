"""One cross-branch parity above the two observed prefixes."""
from collections import Counter
from functools import cache
from pathlib import Path
from math import log2
import json
from bands import Bands
class Mixed:
    def __init__(self,n,l,r,fixed=0,value=0):
        self.b=Bands(n,l+1,r+1,fixed,value);self.l,self.r=l,r
        a=self.b.a;L=self.b.lanes
        self.tog=[(1<<(l//a) if j==l%a else 0)|(1<<(r//a+L) if j==r%a else 0) for j in range(a)]
    @cache
    def step(self,j,s0,s1):
        result={};select=self.tog[j]
        for v,st in enumerate((s0,s1)):
            for tag,dest in self.b.step(j,st):
                p=v^((tag&select).bit_count()&1)
                row=result.setdefault(tag&~select,[0,0]);row[p]|=dest
        return tuple((a,b) for a,b in result.values())
    def count(self):
        b=self.b;v={(b.start,0):1}
        for j in range(b.a):
            nxt=Counter()
            for (st,st1),num in v.items():
                for dest in self.step(j,st,st1):nxt[dest]+=num
            v=nxt
        ans=sum(((int(bool(s&b.final))+int(bool(t&b.final)))*num) for (s,t),num in v.items())
        b.clear();self.step.cache_clear();return ans
if __name__=='__main__':
    out=[]
    for n in (12,16,20,24,28,64):
        for d in (0,1,2,4):
            for l in range(d,n):
                r=n+d-1-l
                z=Mixed(n,l,r).count()
                out.append(dict(n=n,d=d,left=l,right=r,words=z,log2=log2(z)))
            print(min((v for v in out if v['n']==n and v['d']==d),key=lambda v:v['words']),flush=True)
    Path('mixed.json').write_text(json.dumps(out,indent=1)+'\n')
