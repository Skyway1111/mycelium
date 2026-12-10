"""Full planted physical fibers, their binary Hilbert functions and affine-cover optima."""
from collections import Counter
from itertools import combinations
from tiles import insert

SEED=0x61b984c9b31eec45
STRIDE=0x9e3779b97f4a7c15
K1=0xbf58476d1ce4e5b9
NATIVE=0x94d049bb133111eb
TAP=0xd1b54a32d192ed03

def fiber(n, k2, seed=SEED, mode='planted'):
    a=(30*n+32)//64
    b=(27*n+32)//64
    q=(n-a)//2
    p=n-q
    mask=(1<<n)-1
    def raw(u):return u^(u>>a)
    def mix(v):
        y=v*K1&mask
        return (y^(y>>b))*k2&mask
    lo=raw(seed&mask)&((1<<p)-1)
    key=raw((seed+STRIDE)&mask)&((1<<q)-1)
    def pairs():
        for z in range(1<<q):
            v=lo|(z<<p)
            u=v^(v>>a)^(v>>(2*a))
            vh=raw((u+STRIDE)&mask)
            yield vh&((1<<q)-1),v,vh
    if mode=='small':
        counts=Counter(c for c,_,_ in pairs())
        key=min(counts,key=lambda c:(counts[c],c))
    xs=[mix(v)|(mix(vh)<<n) for c,v,vh in pairs() if c==key]
    return key,xs

def evalspace(xs,n):
    t=len(xs)
    allbits=(1<<t)-1
    cols=[sum((x>>i&1)<<j for j,x in enumerate(xs)) for i in range(2*n)]
    space={}
    insert(space,allbits)
    dims=[1]
    while len(space)<t:
        prev=list(space.values())
        for word in cols:
            for f in prev:
                insert(space,f&word)
            if len(space)==t:break
        dims.append(len(space))
    return dims

def deps(xs):
    basis={}
    code=[]
    for i,x in enumerate(xs):
        y=(x<<1)|1
        word=1<<i
        while y:
            p=y.bit_length()-1
            if p not in basis:
                basis[p]=(y,word)
                break
            v,w=basis[p]
            y^=v
            word^=w
        if not y:code.append(word)
    return code

def energy(xs):
    c=Counter(a^b for a,b in combinations(xs,2))
    return len(xs)**2+4*sum(k*k for k in c.values())

def tight_cover(xs,n):
    """The planted cases have at most one affine dependence, or a cheap full hull."""
    h=len(xs)
    code=deps(xs)
    d=h-len(code)-1
    unit=1<<n
    one=unit+(1<<d)
    if one<=2*unit:
        return 1,1<<d
    if len(code)>1:
        raise ValueError("dependency enumeration required")
    # For a split of size j, the unique dependence, when present, lies
    # entirely on one side or straddles the split.
    best=one,1,1<<d
    for j in range(1,h):
        weight=code[0].bit_count() if code else 0
        nullities=[(0,0)]
        if code and weight<=j:nullities.append((1,0))
        if code and weight<=h-j:nullities.append((0,1))
        for a,b in nullities:
            vol=(1<<(j-1-a))+(1<<(h-j-1-b))
            best=min(best,(2*unit+vol,2,vol))
    if best[0]>=3*unit:
        raise ValueError("three or more flats need consideration")
    return best[1:]

if __name__=='__main__':
    print('n,family,raw_short,H,affine_dimension,energy,hilbert,flats,volume')
    for n in [*range(12,25),64]:
        for name,mult in [('native',NATIVE),('tap',TAP)]:
            key,xs=fiber(n,mult,mode='small' if n==64 else 'planted')
            hd=evalspace(xs,n)
            r,v=tight_cover(xs,n)
            print(n,name,key,len(xs),hd[1]-1,energy(xs),'/'.join(map(str,hd)),r,v,sep=',')
