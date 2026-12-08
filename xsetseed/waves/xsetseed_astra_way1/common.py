import random

K = 0x94D049BB133111EB
K1 = 0xBF58476D1CE4E5B9
G = 0x9E3779B97F4A7C15

def basis(words):
    pivots = {}
    for x in words:
        while x:
            i = x.bit_length()-1
            if i not in pivots:
                pivots[i] = x
                break
            x ^= pivots[i]
    return pivots

def linear(rows, x):
    return sum(((x & row).bit_count() & 1) << i for i,row in enumerate(rows))

def invrows(rows):
    n = len(rows)
    tab = [r | (1 << (n+i)) for i,r in enumerate(rows)]
    for i in range(n):
        j = next(j for j in range(i,n) if tab[j] >> i & 1)
        tab[i],tab[j]=tab[j],tab[i]
        for j in range(n):
            if j!=i and tab[j] >> i & 1:
                tab[j] ^= tab[i]
    return [r>>n for r in tab]

def instance(n, trial=0):
    rng=random.Random(0xaced70 + n*1237 + trial*7927)
    while True:
        rows = [rng.getrandbits(n) for _ in range(n)]
        if len(basis(rows))==n:
            break
    seed = rng.getrandbits(n)
    offseed = rng.getrandbits(n)
    mask=(1<<n)-1
    a=(30*n+32)//64
    s=(27*n+32)//64
    def first(z):
        z &= mask
        return K1*(z^(z>>a))&mask
    delta=(first(offseed+G)-first(offseed))&mask
    def f(y):
        y &= mask
        return K*(y^(y>>s))&mask
    target=f(seed)^linear(rows,f(seed+delta))
    return rows,delta,target,seed,s

def ainv(w,s,n):
    z = w
    for i in range(s,n,s):
        z = z ^ (w>>i)
    return z

