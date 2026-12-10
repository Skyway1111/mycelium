import json, random
from pathlib import Path
import numpy as np
G=0x9e3779b97f4a7c15
K1=0xbf58476d1ce4e5b9
K2=0x94d049bb133111eb
DATA=Path(__file__).parent/'data'

def rank(rows):
    piv={}
    for w in rows:
        while w:
            k=w.bit_length()
            if k not in piv:
                piv[k]=w
                break
            w^=piv[k]
    return len(piv)

def params(n):
    return (1<<n)-1,(30*n+32)//64,(27*n+32)//64

def generate(n,trial=0,rounds=2):
    mask,a,b=params(n)
    rng=random.Random(920731+2003*n+trial)
    while True:
        rows=[rng.getrandbits(2*n) for _ in range(n)]
        if rank(rows)==n: break
    plant=rng.getrandbits(n)
    def first(u):return ((u^(u>>a))*K1)&mask
    def second(y):return ((y^(y>>b))*K2)&mask
    y=first(plant); yh=first((plant+G)&mask)
    z=second(y)|(second(yh)<<n)
    return dict(n=n,trial=trial,rounds=rounds,rows=rows,t=sum(((z&r).bit_count()%2)<<i for i,r in enumerate(rows)),offset=G&mask if rounds==2 else (yh-y)&mask,plant=plant if rounds==2 else y)

def enumerate_ref(inst,pos=None,base=0):
    n,r=inst['n'],inst['rounds']; m,a,b=params(n)
    pos=list(range(n)) if pos is None else pos
    idx=np.arange(1<<len(pos),dtype=np.uint64)
    if pos==list(range(n)):seed=idx
    else:
        seed=np.full(idx.shape,base,dtype=np.uint64)
        for j,bit in enumerate(pos):seed|=((idx>>j)&1)<<bit
    mask=np.uint64(m)
    def F(w):
        if r==2:w=((w^(w>>a))*np.uint64(K1))&mask
        return ((w^(w>>b))*np.uint64(K2))&mask
    x=F(seed); h=F((seed+np.uint64(inst['offset']))&mask)
    alive=seed
    for i,row in enumerate(inst['rows']):
        ok=(np.bitwise_count((x&np.uint64(row&m))^(h&np.uint64(row>>n)))&1)==(inst['t']>>i&1)
        alive,x,h=alive[ok],x[ok],h[ok]
        if not alive.size:break
    return list(map(int,alive))

def lookup(n,trial,r):
    return json.loads((DATA/f'i_{n}_{trial}_{r}.json').read_text())

if __name__=='__main__':
    for n in range(8,21,2):
        for s in range(3):
            for r in (1,2):
                inst=generate(n,s,r)
                inst['oracle']=enumerate_ref(inst)
                assert inst['plant'] in inst['oracle']
                (DATA/f'i_{n}_{s}_{r}.json').write_text(json.dumps(inst))
