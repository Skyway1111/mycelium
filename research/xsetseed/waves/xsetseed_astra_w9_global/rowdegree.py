"""Exact dimensions of low-degree parity combinations on a selected physical fiber."""
import csv
from functools import reduce
from itertools import combinations
import sys
import numpy as np
from fiber import insert,run,transform


def check(n,key,c,syndrome,membership,values,valid,target):
    q=c.q
    width=len(values)
    full=(1<<width)-1
    def pack(a):
        return int.from_bytes(np.packbits(a,bitorder='little').tobytes(),'little')
    coords=np.arange(width,dtype=np.uint64)
    vs=[pack((coords>>i)&1) for i in range(q)]
    outs=[pack(((values>>i)&1)*valid) for i in range(n)]
    outside=full^pack(valid)
    by_degree=[[] for _ in range(q+1)]
    def cubes(a,use):
        if not np.any(use):return
        if np.all(use):
            for j,coeff in enumerate(transform(a)):
                by_degree[j.bit_count()].append(int(coeff))
        else:
            mid=len(a)//2
            cubes(a[:mid],use[:mid]);cubes(a[mid:],use[mid:])
    cubes(values,valid)
    upper=int(valid.sum()).bit_length()-1
    tiny=int(valid.sum())<=512
    if tiny:
        select=np.flatnonzero(valid)
        domain=(1<<len(select))-1
        pvars=[pack((coords[select]>>j)&1) for j in range(q)]
        pouts=[pack((values[select]>>j)&1) for j in range(n)]
        mono={}
    for degree in range(upper+1):
        high={}
        for terms in by_degree[degree+1:]:
            for term in terms:
                insert(high,term)
        local=len(high)
        if tiny:
            for comb in combinations(pvars,degree):
                insert(mono,reduce(int.__and__,comb,domain))
            aug=dict(mono)
            for word in pouts:insert(aug,word)
            yield n,key,degree,n-local,n-len(aug)+len(mono)
            continue
        if local<n and degree<upper:
            # Every annihilator from the subcubes already belongs to the global obstruction space.
            pivots={}
            done=False
            for weight in range(q-degree):
                for subset in combinations(vs,weight):
                    ev=reduce(int.__and__,subset,full)
                    row=ev&outside
                    value=sum(((ev&col).bit_count()&1)<<j for j,col in enumerate(outs))
                    while row:
                        idx=row.bit_length()
                        if idx not in pivots:
                            pivots[idx]=row,value
                            break
                        v,s=pivots[idx];row^=v;value^=s
                    if not row:insert(high,value)
                    if len(high)==n:
                        done=True
                        break
                if done:break
        yield n,key,degree,n-local,n-len(high)


if __name__=='__main__':
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow('n key degree cube_kernel actual_kernel'.split())
    for n in map(int,sys.argv[1:] or [*range(12,25),64]):
        for small in ([False,True] if n==64 else [False]):
            out.writerows(run(n,small,check))
