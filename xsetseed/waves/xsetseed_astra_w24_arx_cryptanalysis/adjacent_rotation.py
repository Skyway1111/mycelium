from collections import Counter,defaultdict
from itertools import combinations
from math import gcd
import sys
from proofs import G, registers, rot

def possible_words(n,r):
    N=1<<n; A=(1<<r)-1; B=(1<<(n-r))-1; d=gcd(A,B)
    step=B//d
    inv=pow(A//d,-1,step) if step>1 else 0
    def words(delta):
        g=delta%N
        for C in (g,g-N):
            if C%d:continue
            lo=max(0,-((-C)//A));hi=min(B,(C+A*B)//A)
            residue=(C//d)*inv%step
            for l in range(lo+(residue-lo)%step,hi+1,step):
                h=(A*l-C)//B
                yield (h<<(n-r))|l
    return words
def modular_words(n,r):
    N=1<<n; k=(1<<r)-1;d=gcd(k,N-1);step=(N-1)//d
    inv=pow(k//d,-1,step) if step>1 else 0
    def words(delta):
        z=delta%N
        for c in (z,z-N):
            if c%d:continue
            first=(c//d)*inv%step
            for u in range(first,N,step):
                if rot(u,r,n)-u==c:yield u
    return words
def sweep(n,raw_oracle=False,maximum=3):
    N=1<<n; mask=N-1; f=lambda u:registers(u,n)[-1]
    union=[set() for _ in range(maximum+1)]
    best_raw=[(0,0,0)]*(maximum+1); best_pair=[(0,0,0,0)]*(maximum+1)
    exact_zero=[0]*(maximum+1); total=[0]*(maximum+1)
    for r in range(1,n):
        words=possible_words(n,r); independent=modular_words(n,r)
        oracle=defaultdict(list)
        if raw_oracle:
            for u in range(N):
                d=((u+G)&mask)^rot(u,r,n)
                if d.bit_count()<=maximum:oracle[d].append(u)
        for weight in range(maximum+1):
            for bits in combinations(range(n),weight):
                d=sum(1<<j for j in bits)
                found=[]
                # The signed displacement equals d-2s where s are the set
                # bits of the rotated input inside d.
                s=d
                while True:
                    delta=G-d+2*s
                    candidates=sorted(words(delta))
                    assert candidates==sorted(independent(delta))
                    for u in candidates:
                        if rot(u,r,n)&d==s:found.append(u)
                    if not s:break
                    s=(s-1)&d
                if raw_oracle:assert sorted(found)==oracle[d]
                if not found:continue
                assert len(set(found))==len(found)
                outputs=Counter()
                for u in found:
                    assert ((u+G)&mask)==(rot(u,r,n)^d)
                    outputs[f((u+G)&mask)^rot(f(u),r,n)]+=1
                count,e=max((count,e) for e,count in outputs.items())
                best_pair[weight]=max(best_pair[weight],(count,r,d,e))
                best_raw[weight]=max(best_raw[weight],(len(found),r,d))
                union[weight].update(found); total[weight]+=len(found);exact_zero[weight]+=outputs[0]
    for w in range(maximum+1):print('adjrot',n,w,'distinct',len(union[w]),'occurrences',total[w],
                              'zero_out',exact_zero[w],'best_raw',*best_raw[w],'best_pair',*best_pair[w],flush=True)
    print('adj_union',n,len(set.union(*union)),flush=True)
if __name__=='__main__':
    for n in (5,8):
        N=1<<n
        for r in range(1,n):
            words=possible_words(n,r)
            for delta in range(N):
                direct=[u for u in range(N) if (rot(u,r,n)-u)%N==delta]
                assert sorted(words(delta))==direct and len(direct)<=1<<gcd(r,n)
    for arg in sys.argv[1:]:
        n=int(arg);sweep(n,n<=16)
