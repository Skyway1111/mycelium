"""Exact prefix image under arbitrary fixed raw-seed bits, reading all a-bit bands in parallel."""
from collections import Counter
from functools import cache
from math import log2
from pathlib import Path
import json
from language import G,K1
class Bands:
    def __init__(self,n,left,right,fixed=0,value=0):
        self.n,self.left,self.right=n,left,right
        self.a=a=(30*n+32)//64
        self.lanes=L=(n+a-1)//a
        size=1<<L; self.start=0;self.final=0;self.transitions=[]
        for guess in range(0,size,2):
            self.start|=1<<(guess*size+guess)
            for c in range(size):
                if (c^guess>>1)&((size>>1)-1)==0:self.final|=1<<(guess*size+c)
        for j in range(a):
            positions=list(range(j,n,a)); live=len(positions);m=(1<<live)-1
            take=lambda word:sum(((word>>p)&1)<<t for t,p in enumerate(positions))
            stride=take(G);keep=take(fixed);bits=take(value)&keep
            needl=sum(1<<t for t,p in enumerate(positions) if p<left)
            needh=sum(1<<t for t,p in enumerate(positions) if p<right)
            cfg={}
            for guess in range(0,size,2):
                for c in range(size):
                    row=[]
                    for x in range(m+1):
                        if x&keep!=bits:continue
                        xp=(x^stride^c)&m
                        y=(x^(x>>1))&needl
                        yp=(xp^(xp>>1))&needh
                        carry=((x&stride)|(c&(x^stride)))&m | c&~m
                        row.append((y|(yp<<L),1<<(guess*size+carry)))
                    cfg[guess*size+c]=row
            self.transitions.append(cfg)
    @cache
    def step(self,j,st):
        out={}
        while st:
            bit=st&-st;st-=bit
            for tag,res in self.transitions[j][bit.bit_length()-1]:
                out[tag]=out.get(tag,0)|res
        return tuple(out.items())
    def count(self):
        v={self.start:1}
        for j in range(self.a):
            nxt=Counter()
            for st,num in v.items():
                for _,dest in self.step(j,st):nxt[dest]+=num
            v=nxt
        return sum(num for st,num in v.items() if st&self.final)
    def words(self):
        L=self.lanes
        @cache
        def viable(j,st):
            if j==self.a:return bool(st&self.final)
            return any(viable(j+1,ss) for _,ss in self.step(j,st))
        def walk(j,st,v,h):
            if j==self.a:
                if st&self.final:yield v*K1%2**self.left,h*K1%2**self.right
                return
            for tag,dest in self.step(j,st):
                if not viable(j+1,dest):continue
                spread=lambda x:sum(((x>>i)&1)<<(j+i*self.a) for i in range(L))
                yield from walk(j+1,dest,v|spread(tag),h|spread(tag>>L))
        yield from walk(0,self.start,0,0)
    def clear(self):self.step.cache_clear()
if __name__=='__main__':
    out=[]
    for n in (12,16,20,24,28,64):
        for d in (0,1,2,4):
            for l in range(d,n+1):
                r=n+d-l
                # Each single-branch projection is onto. A proven lower bound skips losing cuts.
                z=next((v['words'] for v in reversed(out) if v['n']==n and v['d']==d and v['left']==v['right']),None)
                if (1<<max(l,r))>(z or 1<<n):continue
                b=Bands(n,l,r);cnt=b.count();b.clear()
                out.append(dict(n=n,d=d,left=l,right=r,words=cnt,log2=log2(cnt)))
            best=min((v for v in out if v['n']==n and v['d']==d),key=lambda v:v['words'])
            print(best,flush=True)
        Path('prefix_all.json').write_text(json.dumps(out,indent=1)+'\n')
