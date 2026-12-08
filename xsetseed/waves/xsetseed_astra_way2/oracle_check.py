"""Check the transcript transposition proof at small sizes by direct permutation modification."""
from itertools import combinations
from instance import *
def test(n,k,seed,charts):
    N=1<<n;q=1<<k;r=random.Random(seed);p=list(range(N));r.shuffle(p)
    L=lambda x:x%q;H=(lambda x:x%q) if charts=='same' else (lambda x:(x>>k)%q)
    m=N//2+(2 if k==1 else 1);target=1
    passed=0
    for U in combinations(range(N),m):
        for i in U:
            j=(i-1)%N
            current=(L(p[j])^H(p[i]))==target
            x=next((a for a in U if a!=j and ((L(p[j])^H(p[a])==target)!=current)),None)
            if x is not None:
                p[i],p[x]=p[x],p[i]
                assert (L(p[j])^H(p[i])==target)!=current
                p[i],p[x]=p[x],p[i]
                break
        else:raise AssertionError((U,p))
        passed+=1
    return passed
if __name__=='__main__':
    for n,k in ((3,1),(4,2)):
        for ch in ('same','independent'):
            print(n,k,ch,sum(test(n,k,seed,ch) for seed in range(12)))
