"""Exact layer-symmetrized minimax error for a planted binary group identifier."""
from fractions import Fraction as Q
from itertools import combinations
from math import comb


def rank(matrix,prime):
    piv={}
    for row in matrix:
        v=list(map(int if prime else Q,row))
        for j in range(len(v)):
            if not v[j]: continue
            if j not in piv:
                inv=pow(v[j],-1,prime) if prime else 1/v[j]
                piv[j]=[a*inv%prime if prime else a*inv for a in v]
                break
            q=v[j]
            v=[(a-q*b)%prime if prime else a-q*b for a,b in zip(v,piv[j])]
    return len(piv)


def solve_square(matrix,b):
    a=[[Q(x) for x in row]+[Q(v)] for row,v in zip(matrix,b)]
    for j in range(len(a)):
        k=next((i for i in range(j,len(a)) if a[i][j]),None)
        if k is None: return
        a[j],a[k]=a[k],a[j]
        a[j]=[v/a[j][j] for v in a[j]]
        for i in range(len(a)):
            if i!=j:
                q=a[i][j]
                a[i]=[v-q*w for v,w in zip(a[i],a[j])]
    return [row[-1] for row in a]


def error(d,j,prime):
    pts=range(1<<d)
    features=[z for z in pts if z.bit_count()<=j]
    rows=[[int(x&m==m) for m in features] for x in pts]
    aug=[r+[int(x==0)] for x,r in zip(pts,rows)]
    profiles=set()
    for subset in range(1<<(1<<d)):
        keep=[x for x in pts if (subset>>x)&1]
        if rank([rows[x] for x in keep],prime)!=rank([aug[x] for x in keep],prime):
            continue
        profiles.add(tuple(sum(x.bit_count()==i for x in keep) for i in range(d+1)))
    live=[u for u in profiles if not any(v!=u and all(x>=y for x,y in zip(v,u)) for v in profiles)]
    weights=[[Q(x,comb(d,i)) for i,x in enumerate(u)] for u in live]
    # Minimize z over distributions of input layers, bounding each score by z.
    inequalities=[[*row,-1] for row in weights]
    inequalities += [[-int(i==j) for i in range(d+1)]+[0] for j in range(d+1)]
    opt=Q(1)
    for active in combinations(inequalities,d+1):
        sol=solve_square([[1]*(d+1)+[0],*active],[1]+[0]*(d+1))
        if sol and sol[-1]<opt and all(sum(x*y for x,y in zip(row,sol))<=0 for row in inequalities):
            opt=sol[-1]
    result=1-opt
    if prime==2:
        assert result==Q((1<<(d-j))-1,(1<<d)+(1<<(d-j))-2)
    return result


if __name__=='__main__':
    print('bits,degree,prime_or_characteristic_zero,min_error')
    for d in (1,2,3):
        for j in range(d+1):
            for prime in (2,3,5,0):
                print(d,j,prime,error(d,j,prime),sep=',')
