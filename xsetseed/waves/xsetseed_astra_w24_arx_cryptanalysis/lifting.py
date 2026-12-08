from fractions import Fraction
from algebra import columns
from proofs import G, rank, registers, shifts, invert
def analyze(n):
    a,b=shifts(n); cols=columns(n)
    def checks(p):
        return n-rank(cols[s*n+i] for s in (0,1) for i in range(p,n))
    def pnone(p):
        if 2*p>n:return Fraction(0)
        chance=Fraction(1)
        for i in range(n):
            chance*=Fraction((1<<(2*n))-(1<<(2*p+i)),(1<<(2*n))-(1<<i))
        return chance
    L=n-a-b
    zero=(1<<(2*L))-1-sum(1<<(2*i) for i in range(L))
    print('unequal_pivots',n,L,zero)
    q=n-1-a-b
    print('lift',n,'last',q,'checks',checks(q),'probability_any',float(1-pnone(q)),
          'first_observed',next(p for p in range(n+1) if checks(p)))
    if n==64:
        for p in (6,7,10,27,31,32,33,36,37):
            print('prefix',p,checks(p),float(1-pnone(p)))
    u0,u1=0,1<<b
    assert (u0>>a,u0%2)==(u1>>a,u1%2) and ((registers(u0,n)[4]^registers(u1,n)[4])&1)
    seen={}
    for y in (*range(64),*(1<<b|i for i in range(64))):
        u=invert(y,2,n); f=registers(u,n)[4]&1; key=y>>(n-b),u&1
        if (key,1-f) in seen:
            other=seen[key,1-f]
            assert other&1==u&1 and registers(other,n)[2]>>(n-b)==y>>(n-b)
            assert (registers(other,n)[4]^registers(u,n)[4])&1
            print('high_y_counterexample',n,hex(other),hex(u))
            break
        seen[key,f]=u
    else:raise AssertionError
def test():
    for n in (8,12):
        N=1<<n;a,b=shifts(n);fs=[registers(u,n)[4] for u in range(N)]
        L=n-a-b
        assert all((fs[u]^fs[N-1-u])&((1<<(L+1))-1)==1<<L for u in range(N))
        side=1<<(L+1); joint=[[0]*side for _ in range(side)]
        for u in range(N):joint[fs[u]&(side-1)][fs[(u+G)%N]&(side-1)]+=1
        assert all(joint[l][h]==joint[h^(1<<L)][l^(1<<L)] for l in range(side) for h in range(side))
        for alpha in range(1<<L):
            for beta in range(1<<L):
                if alpha.bit_length()!=beta.bit_length():
                    assert sum((-1)**(((alpha&fs[u])^(beta&fs[(u+G)%N])).bit_count()&1) for u in range(N))==0
        for j in range(n):
            p=max(0,j-a-b)
            for x in range(1<<j):
                for stride in (0,G):
                    diff=0
                    for u in range(x,N,1<<j):diff|=fs[(u+stride)%N]^fs[(x+stride)%N]
                    assert (diff&-diff)==1<<p
if __name__=='__main__':
    test()
    for n in (12,16,20,24,32,64):analyze(n)
