import json,random,sys
import numpy as np
from common import K,ainv,basis
from structure import Model,U
MODES=('y_low','y_high','w_low','w_high','xh_low','xh_high','inverse_xh_low','inverse_xh_high')
class Symbolic:
    def __init__(self,n):
        self.n=n;self.nonlin={};self.index=n+1
    def product(self,a,b):
        x,y=a&~1,b&~1
        z=(a&b&1)^(x if b&1 else 0)^(y if a&1 else 0)
        if not x or not y:return z
        if x==y:return x^z
        key=(min(x,y),max(x,y))
        if key not in self.nonlin:
            self.nonlin[key]=1<<self.index;self.index+=1
        return z^self.nonlin[key]
    def add(self,a,b):
        res=[];c=0
        for x,y in zip(a,b):
            res.append(x^y^c)
            c=x^self.product(x^y,x^c)
        return res
    def const(self,z):
        return [z>>i&1 for i in range(self.n)]
    def mul(self,a,k):
        total=[0]*self.n
        for i in range(self.n):
            if k>>i&1:total=self.add(total,[0]*i+a[:self.n-i])
        return total
    def shiftxor(self,a,s,inverse=False):
        z=a[:]
        for j in range(s,self.n,s):
            for i in range(self.n-j):z[i]^=a[i+j]
            if not inverse:break
        return z
    def neg(self,a):return self.add([x^1 for x in a],self.const(1))
    def mat(self,rows,a):
        from functools import reduce
        from operator import xor
        return [reduce(xor,(a[j] for j in range(self.n) if row>>j&1),0) for row in rows]

def symbolic(model,mode,fixed,p):
    n,s=model.n,model.s
    a=Symbolic(n)
    mask=((1<<p)-1) << (n-p if mode.endswith('high') else 0)
    z=[fixed>>i&1 if mask>>i&1 else 1<<(i+1) for i in range(n)]
    def fi(x):return a.shiftxor(a.mul(x,pow(K,-1,1<<n)),s,True)
    def f(y):return a.mul(a.shiftxor(y,s),K)
    def plus(x,v):return a.add(x,a.const(v))
    def combine(x,y):return [v^b for v,b in zip(x,y)]
    if mode.startswith('inverse'):
        diff=a.add(fi(z),a.neg(fi(combine(a.mat(model.rows,z),a.const(model.t)))))
        return diff
    if mode.startswith('xh'):
        yh=fi(z);y=plus(yh,-model.d)
        return combine(f(y),a.mat(model.rows,z))
    if mode.startswith('w'):
        y=a.shiftxor(z,s,True);xl=a.mul(z,K)
    else:y=z;xl=f(z)
    return combine(xl,a.mat(model.rows,f(plus(y,model.d))))

def rank_target(vecs,target):
    piv=basis(vecs)
    x=target
    while x and x.bit_length()-1 in piv:x^=piv[x.bit_length()-1]
    return len(piv),x==0

def word_values(m,mode,z):
    if mode.startswith('inverse'):return m.invdiff(z)
    if mode.startswith('xh'):
        return m.f((m.fi(z)-U(m.d))&U(m.mask))^m.mat(z)
    if mode.startswith('w'):z=ainv(z,m.s,m.n)
    return m.syndrome(z)

def measure(m,mode,fixed,p,seed):
    n=m.n;free=n-p;high=mode.endswith('high')
    con=(fixed & ~((1<<free)-1)) if high else (fixed & ((1<<p)-1))
    rng=random.Random(seed)
    if free<=14:
        zz=np.arange(1<<free,dtype=U);complete=True
    else:
        zz=np.array([0]+[rng.getrandbits(free) for i in range(511)],dtype=U);complete=False
    zz=(zz if high else zz<<p)|U(con)
    vs=word_values(m,mode,zz)
    target=m.d if mode.startswith('inverse') else m.t
    r,inside=rank_target(map(int,vs^vs[0]),target^int(vs[0]))
    ub=n;reject=False
    if complete or r==n:ub=r
    elif r<n:
        forms=symbolic(m,mode,con,p)
        eqs=basis([((x>>1)<<1)|((x^(target>>i))&1) for i,x in enumerate(forms)])
        reject=0 in eqs
        ub=len(basis(x>>1 for x in forms))
        assert ub>=r
    exact=ub==r
    status='inside' if inside else ('outside' if exact or reject else 'undetermined')
    return [r,ub,status]

def run(n):
    rng=random.Random(1732+n);m=Model(n)
    ans=[]
    for mode in MODES:
        for j in range(3 if n==64 else 4):
            fixed=rng.getrandbits(n)
            profile=[measure(m,mode,fixed,p,1000*n+100*p+j) for p in range(n+1)]
            ans.append(dict(n=n,mode=mode,anchor=hex(fixed),profile=profile))
    return ans
if __name__=='__main__':
    for arg in sys.argv[1:]:
        for result in run(int(arg)):print(json.dumps(result),flush=True)

