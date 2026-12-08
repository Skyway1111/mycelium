"""Exact quadratic gate equations with affine wires, followed by Boolean degree-2 elimination."""
from collections import Counter
import functools, operator, time, sys
from common import *

def nonzero(v):
    while v:
        k=v&-v
        yield k.bit_length()-1
        v^=k

def total(xs):return functools.reduce(operator.xor,xs,0)

class Circuit:
    def __init__(self,f):
        self.f=f;self.gates=[];self.products={};self.cnt=Counter()
    def AND(self,a,b):
        self.cnt['and_requests']+=1
        # Separate constants so x(x+1), x*x and symmetric products normalize.
        x,y=a&~1,b&~1
        z=(b if a&1 else 0)^(x if b&1 else 0)
        if not x or not y:return z
        if x==y:return z^x
        key=tuple(sorted([x,y]))
        if key not in self.products:
            i=self.f+len(self.gates)+1
            self.products[key]=1<<i;self.gates.append((x,y,1<<i))
        return z^self.products[key]
    def add(self,x,y):
        r=[];c=0
        for i,(a,b) in enumerate(zip(x,y)):
            r.append(a^b^c)
            if i+1<len(x):c=a^self.AND(a^b,a^c)
        return r
    def mul(self,x,k):
        n=len(x);r=[0]*n
        for j in nonzero(k&((1<<n)-1)):
            r=self.add(r,[0]*j+x[:n-j])
        return r
    def shift(self,x,s):return [a^(x[i+s] if i+s<len(x) else 0) for i,a in enumerate(x)]

def circuit(I,pos,base,coord='seed',extraD=False):
    n=I['n'];m,a,b=params(n);c=Circuit(len(pos))
    v=[(base>>i)&1 for i in range(n)]
    for j,i in enumerate(pos):v[i]^=2<<j
    if coord=='first':
        u=v[:]
        for i in reversed(range(n-a)):u[i]^=u[i+a]
    else:u=v
    off=I['offset'];const=lambda v:[v>>i&1 for i in range(n)]
    uh=c.add(u,const(off))
    v,vh=c.shift(u,a),c.shift(uh,a)
    if I['rounds']==2:
        y,yh=c.mul(v,K1),c.mul(vh,K1)
    else:y,yh=u,uh
    x=c.mul(c.shift(y,b),K2)+c.mul(c.shift(yh,b),K2)
    eq=[total(x[i] for i in nonzero(row))^(I['t']>>j&1) for j,row in enumerate(I['rows'])]
    if extraD:
        diff=c.add(vh,c.add([s^1 for s in v],const(1)))
        delta=c.mul(diff,K1)
        eq.extend(p^q for p,q in zip(c.add(y,delta),yh))
    return c,eq

def linear_basis(rows):
    piv={}
    for v in rows:
        while v:
            i=v.bit_length()-1
            if i==0:return {0:1}
            if i not in piv:piv[i]=v;break
            v^=piv[i]
    # Eliminate every pivot from the right side.
    out={}
    for i,row in sorted(piv.items()):
        rhs=row^(1<<i)
        for k in list(nonzero(rhs)):
            if k in out:rhs^=(1<<k)^out[k]
        out[i]=rhs
    return out

def xl(c,eq):
    N=c.f+len(c.gates); count=c.cnt.copy(); stages=[]
    while True:
        sub=linear_basis(eq)
        if 0 in sub:return True,stages,count
        def red(v):
            # Each substitution contains only non-pivots.
            for i in nonzero(v):
                if i in sub:v^=(1<<i)^sub[i]
            return v
        piv={};linear=[]
        # Sparse pair columns; Boolean squares and constant products are linear.
        for a,b,z in c.gates:
            a,b,z=red(a),red(b),red(z);q=set()
            for i in nonzero(a):
                for j in nonzero(b):
                    count['pair_products']+=1
                    if i==0 or j==0 or i==j:z^=1<<max(i,j)
                    else:q.symmetric_difference_update([max(i,j)*(N+1)+min(i,j)])
            while q:
                k=max(q)
                if k not in piv:piv[k]=(q,z);break
                p,w=piv[k];count['quadratic_row_xors']+=1
                count['rhs_terms_in_row_xors']+=len(p)
                q^=p;z^=w
            if not q and z:linear.append(z)
        stages.append(dict(free_after_linear=N-len(sub),quadratic_rank=len(piv),new_linear_rows=len(linear)))
        if not linear:return False,stages,count
        eq=eq+linear

def slice_spec(n,f,trial,kind):
    rng=random.Random(8431+111*n+trial)
    if kind=='whole':return list(range(n)),0,'seed'
    if kind in ('high','first-high'):pos=list(range(n-f,n))
    elif kind=='carry-free':
        bits=[i for i in range(1,n) if (G>>(i-1)&1)==(G>>i&1)]
        # Disjoint adjacent pairs, then sample without disturbing their guards.
        order=[]
        for i in bits:
            if not order or i>order[-1]+1:order.append(i)
        pos=sorted(rng.sample(order,f))
        base=rng.getrandbits(n)&~sum(1<<p for p in pos)
        for i in pos:
            base=(base&~(1<<(i-1)))|(G&(1<<(i-1)))
        return pos,base,'seed'
    elif kind=='low':pos=list(range(f))
    elif kind=='random':pos=sorted(rng.sample(range(n),f))
    else:raise ValueError(kind)
    return pos,rng.getrandbits(n)&~sum(1<<p for p in pos),'first' if kind=='first-high' else 'seed'

def oracle_slice(I,pos,base,coord):
    if coord=='seed':return enumerate_ref(I,pos,base)
    # Independent scalar verification with inverse first shift.
    n=I['n'];mask,a,b=params(n);ok=[]
    for j in range(1<<len(pos)):
        v=base|sum(((j>>i)&1)<<p for i,p in enumerate(pos))
        u=v;k=a
        while k<n:u^=u>>k;k*=2
        def F(s):
            y=(K1*(s^(s>>a)))&mask
            return K2*(y^(y>>b))&mask
        value=F(u)|(F((u+G)&mask)<<n)
        if all(((value&r).bit_count()&1)==(I['t']>>i&1) for i,r in enumerate(I['rows'])):ok.append(u)
    return ok

def run(n,f,trial,kind,extraD=False):
    I=generate(n,trial);pos,base,coord=slice_spec(n,f,trial,kind)
    ref=oracle_slice(I,pos,base,coord)
    t=time.perf_counter();c,eq=circuit(I,pos,base,coord,extraD);build=time.perf_counter()-t
    start=time.perf_counter();refuted,stages,ops=xl(c,eq);wall=time.perf_counter()-start
    assert not refuted or not ref
    return dict(n=n,f=f,trial=trial,kind=kind,base=base,pos=pos,extraD=extraD,oracle=ref,
                gates=len(c.gates),build=build,refuted=refuted,stages=stages,ops=ops,wall=wall)
if __name__=='__main__':print(json.dumps(run(int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),sys.argv[4],len(sys.argv)>5)))
