"""A physical modular carry cube, its residue reporter, and independent raw-word oracles."""
import argparse
from itertools import product
from random import Random

import numpy as np


def band(lo, hi):
    return ((1 << (hi-lo))-1) << lo


def shift(x,s):
    return x ^ (x >> s)


class Cube:
    def __init__(self,n,wide=False,perturb=False):
        self.n=n
        self.mask=(1 << n)-1
        self.a=(30*n+32)//64
        self.b=(27*n+32)//64
        self.start=n-self.a-self.b
        saddle=(1-1/(2*2**(113/128)-1))/2
        c=self.a-self.b if wide else max(0,round((saddle*n-(self.b-self.start))/2))
        self.h=self.b+c
        self.c=c
        self.free=band(self.start,self.h) | band(0,c)
        self.g=self.mask ^ self.free
        assert c<=self.start<=self.b and self.h<=self.a and not self.free & (self.free >> self.a)
        self.e=min(c,max(1,c//4)) if perturb else 0
        rnd=Random(1415*n+c)
        self.k0=pow(15,-1,self.mask+1)
        self.k1=1 ^ ((rnd.getrandbits(self.e) | int(self.e>0)) << (n-self.e))
        self.k2=self.k0 ^ ((rnd.getrandbits(self.e) | int(self.e>0)) << (n-self.e))
        assert n-self.e-self.b>=self.h and self.h>=4 and n-self.h>=4
        self.groups=[]
        for i in range(c):
            p,q=1 << i,1 << (i+self.b)
            self.groups.append([(0,0),(p,p%15),(q,(p+q)%15),(p+q,q%15)])
        self.groups += [[(0,0),(1 << i,(1 << i)%15)] for i in range(self.start,self.b)]
        assert self.free.bit_count()==2*c+self.b-self.start

    def f(self,u):
        y=(self.k1*shift(u & self.mask,self.a)) & self.mask
        return (self.k2*shift(y,self.b)) & self.mask

    def syndrome(self,u):
        x=self.f(u)
        return x ^ (x >> (self.n-4)) ^ self.f(u+self.g)

    def phases(self,fixed):
        for forced in product(*(blocks for blocks in self.groups[:self.e])):
            raw=sum(x for x,_ in forced)
            if raw & fixed:
                continue
            w=shift(raw,self.b)
            offsets=[(self.f(raw+v)-self.k0*w)&self.mask for v in (0,self.g)]
            assert all(not (u & ((1 << self.h)-1)) for u in offsets)
            labels={}
            for j in range(15):
                high=((j << (self.n-self.h))//15) << self.h
                left,right=((high+v)&self.mask for v in offsets)
                label=left ^ right ^ (left >> (self.n-4))
                assert label not in labels
                labels[label]=(-j*(1 << self.n))%15
            yield raw,w%15,labels

    def report(self,target,fixed=0):
        """Fix an optional subset of cube variables to zero for an audited slice."""
        if target & (((1 << self.h)-1) ^ 15):
            return
        groups=[[(x,r) for x,r in choices if not x & fixed] for choices in self.groups[self.e:]]
        reach=[{0} for _ in range(len(groups)+1)]
        for i in reversed(range(len(groups))):
            reach[i]={(r+s)%15 for _,r in groups[i] for s in reach[i+1]}
        def emit(i,need,raw):
            if i==len(groups):
                yield raw
            else:
                for x,r in groups[i]:
                    rest=(need-r)%15
                    if rest in reach[i+1]:
                        yield from emit(i+1,rest,raw|x)
        for raw,base,labels in self.phases(fixed):
            if target in labels:
                need=(labels[target]-base)%15
                if need in reach[0]:
                    yield from emit(0,need,raw)

    def embedding(self):
        first=self.e
        unit=1 << (first%4)
        sites=list(range(first,self.c,4))
        lo=(self.start+3)//4*4
        r=min(len(sites),(self.b-lo)//8)
        enc=[]
        for j,i in enumerate(sites[:r]):
            # Each nibble lies at a multiple of four. The extra bits cancel unary residues.
            left=(1 << i) | (((-unit)%15) << (lo+8*j))
            right=(1 << (self.b+i)) | ((-unit*(1+(1 << (self.b%4))))%15 << (lo+8*j+4))
            enc.append((left,right))
        return enc


def words(masks, value):
    answer=0
    while value:
        bit=value & -value
        answer |= masks[bit.bit_length()-1]
        value ^= bit
    return answer


def audit(n,wide,perturb):
    cube=Cube(n,wide,perturb)
    fixed=0
    # Only large native wide cubes need a slice. Keep every interacting pair.
    for i in reversed(range(cube.start,cube.b)):
        if (cube.free ^ fixed).bit_count()<=20:
            break
        fixed |= 1 << i
    varying=cube.free ^ fixed
    d=varying.bit_count()
    ids=np.arange(1 << d,dtype=np.uint64)
    raw=np.zeros_like(ids)
    for j,i in enumerate(i for i in range(n) if varying >> i & 1):
        raw |= ((ids >> j)&1) << i
    with np.errstate(over='ignore'):
        high=(raw+np.uint64(cube.g)) & cube.mask
        assert np.all((raw ^ high)==cube.g)
        def physical(seed):
            y=(np.uint64(cube.k1)*(seed ^ (seed >> cube.a))) & cube.mask
            return (np.uint64(cube.k2)*(y ^ (y >> cube.b))) & cube.mask
        left=physical(raw)
        labels=left ^ (left >> (n-4)) ^ physical(high)
    targets=set(int(x) for x in np.unique(labels))
    # Exercise all candidate labels, even unattained residue classes on small cubes.
    for _,_,phase in cube.phases(fixed):
        targets.update(phase)
    outside=0
    while outside in targets:
        outside+=1
    targets.add(outside)
    if cube.h>4:
        targets.add(16)
    hits=empty=0
    for t in sorted(targets):
        expected=raw[labels==t]
        reported=np.fromiter(cube.report(t,fixed),dtype=np.uint64)
        reported.sort()
        assert np.array_equal(reported,expected)
        hits+=len(expected)
        empty+=not len(expected)
    assert hits==len(raw)
    return [n,'wide' if wide else 'saddle',int(perturb),cube.free.bit_count(),d,cube.e,len(targets),len(raw),hits,empty]


def check_minor(n,wide):
    cube=Cube(n,wide,True)
    pairs=cube.embedding()
    r=len(pairs)
    if not r:
        return [n,int(wide),cube.free.bit_count(),cube.e,0,0,0,0]
    left,right=zip(*pairs)
    assert sum(left)+sum(right)==(sum(left)|sum(right)) and (sum(left)|sum(right)) & ~cube.free==0
    if r<=8:
        samples=list(product(range(1 << r),repeat=2))
    else:
        rnd=Random(n+r)
        samples=[(rnd.getrandbits(r),rnd.getrandbits(r)) for _ in range(128)]
    samples += [((1 << i)-1,(1 << r)-1) for i in range(r+1)]
    t=cube.syndrome(0)
    positives=wrapped=0
    for x,y in samples:
        u=words(left,x)|words(right,y)
        assert (u ^ ((u+cube.g)&cube.mask))==cube.g
        weight=(x&y).bit_count()
        assert shift(u,cube.b)%15==(-2*(1 << (cube.e%4))*weight)%15
        assert (cube.syndrome(u)==t)==(weight%15==0)
        positives+=weight%15==0
        wrapped+=weight>=15 and weight%15==0
    return [n,int(wide),cube.free.bit_count(),cube.e,r,len(samples),positives,wrapped]


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('kind',choices=['lists','minor'])
    p.add_argument('n',nargs='*',type=int)
    v=p.parse_args()
    if v.kind=='lists':
        print('n,shape,arbitrary_upper,d,slice_bits,e,targets,oracle_points,hits,empty',flush=True)
        for n in v.n or [*range(12,25),64]:
            for w,padded in [(False,False),(True,True)]:
                print(*audit(n,w,padded),sep=',',flush=True)
    else:
        print('n,wide,d,e,r,checked,positive,positive_weight_at_least_15',flush=True)
        for n in v.n or [*range(12,25),64,256,1024,2048,4096,65536,131072]:
            for wide in ([False,True] if n<=4096 else [False]):
                print(*check_minor(n,wide),sep=',',flush=True)
