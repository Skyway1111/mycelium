"""Exact local integral candidates with cyclic seam partitions and redundant incidence removal."""
from functools import cache
from fractions import Fraction
from random import Random
from itertools import product

from soft import rows


def positions(bits):
    while bits:
        unit=bits & -bits
        yield unit.bit_length()-1
        bits^=unit


def rotate_cycle(k,m,shift):
    # The two low reflections are the alternating edges of one bipartite cycle.
    M=1<<(k+1);groups=[]
    for start in range(0,2*M,m):
        stop=min(2*M,start+m)
        A=B=0
        for j in range(start,stop+1):
            i=(j+shift)%(2*M)
            if i%2:B|=1<<((-i//2) % M)
            else:A|=1<<((i//2) % M)
        groups.append((A,B))
    return groups


def seed_cover(L,k,m,shift):
    N=1<<L
    rect=[(((1<<(1<<k))-1)<<(t<<k),)*2 for t in range(1<<(L-k))]
    reps=sum(1<<(i*(1<<(k+1))) for i in range(N>>(k+1)))
    for a,b in rotate_cycle(k,m,shift):
        rect.append((a*reps,b*reps))
    return rect


def peel(rect,graph,seed):
    n=len(graph)
    byrow=[set() for _ in graph];bycol=[set() for _ in graph]
    for i,(a,b) in enumerate(rect):
        for x in positions(a):byrow[x].add(i)
        for y in positions(b):bycol[y].add(i)
    coords=[(j,i,x) for j,group in enumerate((byrow,bycol)) for x,labels in enumerate(group) for i in labels]
    Random(seed).shuffle(coords)
    for j,i,x in coords:
        lists=bycol if j else byrow
        a,b=rect[i]
        targets=graph[x] & (a if j else b)
        for t in lists[x]:
            if t!=i:targets&=~rect[t][1-j]
            if not targets:break
        if not targets:
            lists[x].remove(i)
            if j:b&=~(1<<x)
            else:a&=~(1<<x)
            rect[i]=(a,b)
    for x in range(n):
        merged=0
        for i in byrow[x]: merged|=rect[i][1]
        assert graph[x]&~merged==0
    return [(a,b) for a,b in rect if a and b]


def objective(rect,n):
    left=sum(a.bit_count() for a,b in rect)
    right=sum(b.bit_count() for a,b in rect)
    area=sum(a.bit_count()*b.bit_count() for a,b in rect)
    return Fraction((left*right)**3*area**2,n**10),(left,right,area)


@cache
def ten_bit_keys():
    n=1024
    rect=peel(seed_cover(10,5,4,0),rows(10,0,0),504)
    assert objective(rect,n)[1]==(2558,2048,81856)
    sides=[[[] for _ in range(n)] for _ in range(2)]
    for label,pair in enumerate(rect):
        for side,mask in enumerate(pair):
            for x in positions(mask):sides[side][x].append(label)
    return sides


if __name__=='__main__':
    import sys
    print('L,k,arc,shift,squared_objective,left_sum,right_sum,area_sum')
    for L in (list(map(int,sys.argv[1:])) or range(6,11)):
        n=1<<L; graph=rows(L,0,0);best=(1.,None)
        for k,m,shift in product(range(2,L-1),range(2,10),range(2)):
            cover=peel(seed_cover(L,k,m,shift),graph,100*k+m+shift)
            val,mom=objective(cover,n)
            if best[1] is None or val<best[0]:best=(val,(k,m,shift,*mom))
        val,(k,m,shift,*mom)=best
        print(L,k,m,shift,float(val),*mom,sep=',',flush=True)
