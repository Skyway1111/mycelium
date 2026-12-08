from pathlib import Path
import json, random
import numpy as np

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / 'xsetseed_astra_comb4'
INST = {r['n']: r for r in map(json.loads, (OLD/'instances.jsonl').read_text().splitlines())}
G, K1, K2 = 0x9e3779b97f4a7c15, 0xbf58476d1ce4e5b9, 0x94d049bb133111eb
def parity(x): return x.bit_count() & 1
def span(words):
    piv = {}
    for w in words:
        while w:
            j = w.bit_length()-1
            if j not in piv:
                piv[j] = w
                break
            w ^= piv[j]
    return piv
def kernel(cols):
    piv, null = {}, []
    for j, c in enumerate(cols):
        v = 1 << j
        while c:
            i = c.bit_length()-1
            if i not in piv:
                piv[i] = c, v
                break
            z, q = piv[i]
            c ^= z; v ^= q
        if not c: null.append(v)
    return null
def solve(cols, target):
    piv = {}
    for j, c in enumerate(cols):
        v = 1 << j
        while c:
            i = c.bit_length()-1
            if i not in piv:
                piv[i] = c, v
                break
            z, q = piv[i]
            c ^= z; v ^= q
    v = 0
    while target:
        j = target.bit_length()-1
        if j not in piv: return None
        z,q = piv[j]
        target ^= z; v ^= q
    return v
def apply(cols,x):
    r=0
    while x:
        bit=x&-x
        r ^= cols[bit.bit_length()-1]; x-=bit
    return r
def columns_to_rows(cols,n):
    return [sum(((c>>i)&1)<<j for j,c in enumerate(cols)) for i in range(n)]
def tables(cols):
    result = []
    for j in range(0,len(cols),8):
        group=cols[j:j+8]
        result.append(np.array([apply(group,v & ((1<<len(group))-1)) for v in range(256)],np.uint64))
    return result
def mat(tabs,x):
    r=np.zeros_like(x)
    for j,tab in enumerate(tabs):
        r ^= tab[(x>>(8*j))&255]
    return r
def unshift(z,s,n):
    while s<n:
        z=z^(z>>s);s*=2
    return z
class Model:
    def __init__(self,n):
        self.n=n; self.m=(1<<n)-1
        self.a=(30*n+32)//64; self.b=(27*n+32)//64
        self.cols=INST[n]['B_columns']; self.target=INST[n]['offset_seed']
        self.bt=tables(self.cols)
        self.bti=tables([solve(self.cols,1<<i) for i in range(n)])
    def mix(self,z):
        y=((z^(z>>self.a))*K1)&self.m
        return ((y^(y>>self.b))*K2)&self.m
    def step(self,z,e,back):
        if e==0: return (z+((-G if back else G)&self.m))&self.m
        if e==5: return mat(self.bti,z^self.target) if back else mat(self.bt,z)^self.target
        if e in (1,9,3,7):
            s=self.a if e in (1,9) else self.b
            return unshift(z,s,self.n) if back==(e in (1,3)) else (z^(z>>s))
        k=K1 if e in (2,8) else K2
        if back==(e in (2,4)): k=pow(k,-1,1<<self.n)
        return z*k&self.m
    def arcs(self,z,start,meet):
        l=r=z; j=start
        while j!=meet:
            l=self.step(l,j,False);j=(j+1)%10
        j=start
        while j!=meet:
            j=(j-1)%10;r=self.step(r,j,True)
        return l,r
def complement(n,base,rng):
    base=list(base); full=list(base)
    while len(full)<n:
        v=rng.getrandbits(n)
        if len(span(full+[v]))>len(full):full.append(v)
    return full[len(base):]
def adapted(model):
    n=model.n; cols=model.cols; k=model.b
    ranges={'joint_low':0,'joint_high':n-k,'joint_middle':(n-k)//2}
    for name,start in ranges.items():
        mask=((1<<k)-1)<<start
        V=kernel([((1<<j)&mask)|((c&mask)<<n) for j,c in enumerate(cols)])
        assert all(v&mask==apply(cols,v)&mask==0 for v in V)
        yield name,V
    # Krylov closure of a vector is a B-invariant cyclic submodule.
    # Try identity-kernels of irreducible factors of degree <=8 first.
    choice=[]
    for deg in range(1,min(9,n)):
        for poly in range((1<<deg)|1,1<<(deg+1),2):
            def poly_at(v):
                x=v; out=0
                for i in range(deg+1):
                    if poly>>i&1:out^=x
                    x=apply(cols,x)
                return out
            V=kernel([poly_at(1<<j) for j in range(n)])
            if 0<len(V)<n:choice.append((abs(n/2-len(V)),poly,V))
    if choice:
        _,poly,V=min(choice,key=lambda x:x[:2])
        assert all(len(span(V+[apply(cols,v)]))==len(V) for v in V)
        yield f'invariant_{poly:x}',V
def fwht(a):
    a=np.array(a,copy=True,order="C")
    h=1
    while h<a.shape[-1]:
        z=a.reshape(-1,2*h);l=z[:,:h].copy(); r=z[:,h:].copy()
        z[:,:h]=l+r;z[:,h:]=l-r;h*=2
    return a
def dump(name,rows):
    (ROOT/name).write_text(''.join(json.dumps(r)+'\n' for r in rows))
