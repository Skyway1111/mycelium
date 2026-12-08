from functools import cache
from math import comb
from random import Random
import argparse
from proofs import registers, G

@cache
def dim(n,d):
    return sum(comb(n,k) for k in range(min(n,d)+1))
def quadratic(x,n):
    original=x
    answer=1|(x<<1)
    while x:
        bit=x&-x;j=bit.bit_length()-1
        answer|=(original&(bit-1))<<(1+n+j*(j-1)//2)
        x^=bit
    return answer
def features(x,n,d):
    if d==2:return quadratic(x,n)
    layers=[1]*(d+1)
    for j in range(n):
        if x>>j&1:
            for k in range(d,0,-1):layers[k]|=layers[k-1]<<dim(j,k)
    return layers[d]
def elimination(rows,size):
    basis=[0]*size; k=0
    for x in rows:
        while x:
            i=x.bit_length()-1
            if not basis[i]:
                basis[i]=x;k+=1;break
            x^=basis[i]
        if k==size:break
    return k
def columns(n):
    with open('matrix.txt') as f:
        for line in f:
            x=line.split()
            if int(x[0])==n:return [int(a,16) for a in x[1:]]
    raise ValueError(n)
def run(n):
    mask=(1<<n)-1; size=dim(3*n,2); rng=Random(0x70aba+n)
    def q(u):
        return registers(u,n)[-1]|registers((u+G)&mask,n)[-1]<<n
    if n<=12:
        seeds=list(range(1<<n));rng.shuffle(seeds)
    else:seeds=[rng.getrandbits(n) for _ in range(size+128)]
    rk=elimination((quadratic(u|(q(u)<<n),3*n) for u in seeds),size)
    print('graphquad',n,rk,size,len(seeds),flush=True)
    if n==12:
        for bit,ann in enumerate((0x49279c0125d52938a104,0x49279c0125d52938a820)):
            assert all(not ((ann&quadratic(u,n)).bit_count()&1) for u in range(1<<n) if q(u)&1==bit)
            print('ann_witness',n,bit,hex(ann),flush=True)
    row=sum((v&1)<<i for i,v in enumerate(columns(n)))
    dsize=dim(n,2); samples=[rng.getrandbits(n) for _ in range(5*dsize+128)] if n>12 else seeds
    values=[q(u) for u in samples]
    for label,component in [('F0',[v&1 for v in values]),('H0',[(v&row).bit_count()&1 for v in values])]:
        for d in (range(1,8) if n==12 else (2,)):
            ranks=[]
            for bit in range(2):
                ranks.append(elimination((features(u,n,d) for u,c in zip(samples,component) if c==bit),dim(n,d)))
            print('ann',n,label,d,dim(n,d),*ranks,flush=True)
            if min(ranks)<dim(n,d):break
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('n',nargs='+',type=int)
    for n in p.parse_args().n:run(n)
