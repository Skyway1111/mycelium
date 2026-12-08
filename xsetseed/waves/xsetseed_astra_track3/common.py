import json
import random
import numpy as np

K1, K2, G = 0xBF58476D1CE4E5B9, 0x94D049BB133111EB, 0x9E3779B97F4A7C15
BASE = 315711
U = np.uint64

class Mixer:
    def __init__(self, n):
        self.n, self.mask = n, U((1 << n)-1)
        self.a, self.b = max(1,(30*n+32)//64), max(1,(27*n+32)//64)
        self.g = U(G) & self.mask
        self.i1, self.i2 = [U(pow(k,-1,1<<n)) for k in (K1,K2)]

    def mix(self, u):
        y = ((u ^ (u >> self.a)) * U(K1)) & self.mask
        return ((y ^ (y >> self.b)) * U(K2)) & self.mask

    def unxor(self, x, a):
        while a < self.n:
            x = x ^ (x >> a)
            a *= 2
        return x

    def raw(self, z, coord):
        if coord == 'x':
            z = (z * self.i2) & self.mask
        if coord in ('x','w'):
            z = self.unxor(z, self.b)
        if coord in ('x','w','y'):
            z = (z * self.i1) & self.mask
        if coord in ('x','w','y','v'):
            z = self.unxor(z,self.a)
        return z

def independent_words(n, rng):
    basis, words = {}, []
    while len(words)<n:
        w = v = rng.getrandbits(n)
        while v and v.bit_length() in basis:
            v ^= basis[v.bit_length()]
        if v:
            basis[v.bit_length()] = v
            words.append(w)
    return words

def rows(n, paired=True, sparse=False):
    rng=random.Random(BASE+n)
    lo=independent_words(n,rng)
    hi=independent_words(n,rng)
    if sparse:
        lo=[1<<j for j in range(n)]
        hi=[1<<(n-1-j) for j in range(n)]
    return list(zip(lo, hi if paired else [0]*n))

def syndrome(m, u, masks):
    a=m.mix(u)
    b=m.mix((u+m.g)&m.mask)
    s=np.zeros(u.shape,dtype=U)
    for j,(x,y) in enumerate(masks):
        p=np.bitwise_count((a&U(x))^(b&U(y))) & 1
        s |= p.astype(U)<<j
    return s

def rearrange(a, pos):
    n=a.size.bit_length()-1
    return a.reshape((2,)*n).transpose([n-1-j for j in reversed(pos)]).reshape(-1)

def wt(n):
    return np.bitwise_count(np.arange(1<<n,dtype=np.uint32))

def save(name,data):
    with open(name+'.json','w') as file:
        json.dump(data,file,separators=(',',':'),allow_nan=False)
        file.write('\n')

def mobius(a, xor=False):
    v=a.copy()
    for i in range(v.size.bit_length()-1):
        z=v.reshape(-1,2,1<<i)
        if xor:
            z[:,1]^=z[:,0]
        else:
            z[:,1]-=z[:,0]
    return v

def walsh(a):
    v=a.astype(np.int64)
    for i in range(v.size.bit_length()-1):
        z=v.reshape(-1,2,1<<i)
        t=z[:,0].copy()
        z[:,0]+=z[:,1]
        z[:,1]=t-z[:,1]
    return v

def metrics(s):
    e=s*s
    total=e.sum()
    if total==0:
        return dict(r10=0,r01=0,r50=0,stable=0,op10=0)
    rem=np.cumsum(e)/total
    rank=lambda eps: int(np.searchsorted(rem,1-eps*eps)+1)
    return dict(r10=rank(.1),r01=rank(.01),r50=rank(.5),stable=float(total/e[0]),op10=int(np.sum(s>.1*s[0])))

