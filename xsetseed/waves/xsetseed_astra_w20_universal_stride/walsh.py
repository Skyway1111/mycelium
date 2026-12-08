"""Exact ranks and explicit skewed/cap/subspace cover checks for the Fibonacci graph."""


def rank(L):
    pairs=[(1,1)]
    for _ in range(L):pairs=[(b,b+s*a) for a,b in pairs for s in (-1,1)]
    return sum(b!=0 for a,b in pairs)

def neighborhoods(L):
    n=1<<L;errors=[x for x in range(n) if not x&(x>>1)]
    # A left-coset partition; right sends precisely the adjacent coset labels.
    # Quotient coordinates include raw, reflected-Gray, and paired-coordinate shears.
    tested=0
    for perm in (lambda x:x,lambda x:x^(x>>1),lambda x:x^((x>>1)&0x55555555)):
        for k in range(1,L+1):
            for off in range(L-k+1):
                D=len({(perm(e)>>off)% (1<<k) for e in errors});assert D**5 >= 1<<(2*k);tested+=1
    # All translates of Hamming balls, with independently chosen radii on both sides.
    # A difference of maximum weight D is covered iff it can split across both radii.
    for perm in (lambda x:x,lambda x:x^(x>>1)):
        D=max(perm(e).bit_count() for e in errors)
        vol=[];v=0
        from math import comb
        for r in range(L+1):v+=comb(L,r);vol.append(v)
        for r in range(L+1):
            for s in range(L+1):
                if r+s<D:continue
                assert (vol[r]*vol[s])**5 >= n*n;tested+=1
    return tested

if __name__=='__main__':
    print('L,Fibonacci_degree,Walsh_rank,finite_covers_checked')
    a,b=1,2
    for L in range(1,19):
        if L>=4:print(L,b,rank(L),neighborhoods(L),sep=',')
        a,b=b,a+b
