"""Determinized two-window addition transducer. Runs from this directory."""
from collections import Counter
from functools import cache
from math import log2
import json
G = 0x9e3779b97f4a7c15
K1 = 0xbf58476d1ce4e5b9

class Language:
    def __init__(self,n,left,right):
        self.n,self.left,self.right=n,left,right
        self.a=(30*n+32)//64
        self.p=max(left,right)
        self.over=max(0,self.p-self.a)
        # The saved prefix of the shifted window is filled on the fly.
        self.start=frozenset((0,d,d,0) for d in (0,1))
    @cache
    def step(self,i,states):
        a,n,p=self.a,self.n,self.p
        g,h=G>>i&1,G>>(a+i)&1
        out=[set() for _ in range(4)]
        for c,d,guess,mem in states:
            if i==a and c!=guess: continue
            for x in ((mem>>(i-a)&1,) if i>=a else (0,1)):
                for y in ((0,) if i+a>=n else (0,1)):
                    z=x^y
                    zp=z^g^c^((h^d) if i+a<n else 0)
                    symbol=(z if i<self.left else 0)|((zp if i<self.right else 0)<<1)
                    m=mem|(y<<i) if i<self.over else mem
                    out[symbol].add(((x+g+c)//2,(y+h+d)//2,guess,m))
        return tuple(frozenset(s) for s in out)
    def accept(self,states):
        if self.p>self.a: return bool(states)
        gap=self.a-self.p
        z=(G>>self.p)&((1<<gap)-1)
        return any((z+c)>>gap<=d0<=((1<<gap)-1+z+c)>>gap for c,d,d0,_ in states)
    def count(self):
        curr={self.start:1}
        for i in range(self.p):
            nxt=Counter()
            for st,num in curr.items():
                for new in self.step(i,st):
                    if new:nxt[new]+=num
            curr=nxt
        return sum(num for st,num in curr.items() if self.accept(st))
    def words(self):
        def visit(i,st,x,y):
            if i==self.p:
                if self.accept(st):
                    yield (K1*x%2**self.left,K1*y%2**self.right)
                return
            for sym,new in enumerate(self.step(i,st)):
                if new:yield from visit(i+1,new,x|((sym&1)<<i),y|((sym>>1)<<i))
        return visit(0,self.start,0,0)
    def clear(self): self.step.cache_clear()
def record(n,d,s):
    l=(n+d)//2+s;r=n+d-l
    obj=Language(n,l,r)
    z=obj.count();obj.clear()
    return dict(n=n,d=d,left=l,right=r,words=z,log2=log2(z))
if __name__=='__main__':
    out=[]
    for n in (12,16,20,24,28,64):
        for d in (0,1,2,4):
            for s in range(-2,3):
                out.append(record(n,d,s))
        print(min((v for v in out if v['n']==n and v['d']==0),key=lambda v:v['words']),flush=True)
        open('linear.json','w').write(json.dumps(out,indent=1)+'\n')
