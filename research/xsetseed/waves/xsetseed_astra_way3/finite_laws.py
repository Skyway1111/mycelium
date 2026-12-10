"""Small-dimensional independent checks for the family-distance formulas."""
import itertools
import math
from collections import Counter
from laws import injections, all_spaces, gl_matrices
from matrices import rank


def mu(n,U):
    k=n-(len(U).bit_length()-1)
    return (-1)**k * (1<<(k*(k-1)//2))


def joint_hamming(n, Qs):
    counts=Counter()
    for U in all_spaces(n):
        poly=Counter({(0,)*len(Qs):1})
        for i in range(n):
            terms=Counter(tuple((x^Q[i]).bit_count() for Q in Qs) for x in U)
            nxt=Counter()
            for a,m in poly.items():
                for b,k in terms.items():
                    nxt[tuple(i+j for i,j in zip(a,b))]+=m*k
            poly=nxt
        for a,m in poly.items():
            counts[min(a)] += mu(n,U)*m
    return +counts


def rank_completion_cdf(n,mask,r):
    spaces=all_spaces(n)
    Us=[U for U in spaces if len(U)==1<<r]
    rowsets=[[{v&m for v in U} for m in mask] for U in Us]
    total=0
    for k in range(1,len(Us)+1):
        for ids in itertools.combinations(range(len(Us)),k):
            allowed=[set.intersection(*(rowsets[j][i] for j in ids)) for i in range(n)]
            count=sum(mu(n,W)*math.prod(sum((v&mask[i]) in a for v in W)
                                         for i,a in enumerate(allowed)) for W in spaces)
            total+=(-1)**(k-1)*count
    return total


def scalar_agreement(n,c):
    N=1<<n
    moments=[0]*(N+1)
    for mask in range(1<<N):
        S=[i for i in range(N) if mask>>i&1]
        Y=[(c*x)%(1<<n) for x in S]
        r=rank(S)
        if rank(Y)==r==rank(x|(y<<n) for x,y in zip(S,Y)):
            moments[len(S)]+=injections(n,n)//injections(n,r)
    result=Counter()
    for k in reversed(range(N+1)):
        result[k]=moments[k]-sum(math.comb(i,k)*result[i] for i in range(k+1,N+1))
    return +result


def main():
    n=3
    M=(1<<n)-1
    R=[[1<<((i-j)%n) for i in range(n)] for j in range(n)]
    mask=[M^(1<<i) for i in range(n)]
    ham,rankband,truth=Counter(),Counter(),Counter()
    for B in gl_matrices(n):
        ham[min(sum((x^y).bit_count() for x,y in zip(B,Q)) for Q in R)]+=1
        rankband[min(rank(x^(s&(1<<i)) for i,x in enumerate(B)) for s in range(1<<n))]+=1
        truth[sum(sum(((row&x).bit_count()%2)<<i for i,row in enumerate(B)) == (3*x&M)
                  for x in range(1<<n))]+=1
    assert ham==joint_hamming(n,R)
    assert all(sum(m for d,m in rankband.items() if d<=r)==rank_completion_cdf(n,mask,r) for r in range(n+1))
    assert truth==scalar_agreement(n,3)
    print(dict(n=n, rotation_min_hamming=dict(sorted(ham.items())),diagonal_min_rank=dict(sorted(rankband.items())),
               scalar3_agreement=dict(sorted(truth.items()))))


if __name__=='__main__':
    main()
