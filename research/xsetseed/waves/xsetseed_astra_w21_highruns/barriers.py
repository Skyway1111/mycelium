"""Integer certificates for support rank and unrestricted neighborhood partitions."""
from itertools import combinations
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent/'xsetseed_astra_w19_rectjoin'))
from markers import raw_rows
from midpoint import constant_neighbors


def fib(length):
    N=1<<length
    code=[sum(((x>>i)&1)*3<<(2*i) for i in range(length//2)) for x in range(1<<(length//2))]
    differences=[e for e in range(N) if e&(e>>1)==0]
    # The even-bit subspace is legal, giving the matching packing upper bound.
    even=sum(1<<i for i in range(0,length,2))
    assert all(((x^y)&((x^y)>>1)==0)==(x==y) for x in code for y in code)
    assert all(e in differences for e in range(N) if e&~even==0)
    # A forced 1 every three positions pins both neighboring error bits to zero.
    centers={i for i in range(1,length,3)}
    if length%3==1:centers.add(length-1)
    bits=[i for i in range(length) if i not in centers]
    base=sum(1<<i for i in centers)
    assert all(any(abs(i-j)==1 for j in centers) for i in bits)
    assert not base&(base>>1)
    assert len(bits)==2*length//3
    for i in bits:
        err=base^(1<<i)
        assert err&(err>>1)
    return len(code),1<<len(bits)


def expansion(length):
    lower=[0,1]
    for dim in range(1,length+1):
        N=1<<dim
        prev=lower
        lower=[min(max(prev[i],k-i)+max(prev[k-i],i)
                   for i in range(max(0,k-N//2),min(k,N//2)+1)) for k in range(N+1)]
    # Initial segments exhibit equality for every cardinality used.
    upper=set()
    for k,s in enumerate((s for r in range(length+1) for s in combinations(range(length),r)),1):
        x=sum(1<<i for i in s)
        upper.add(x)
        upper.update(x^(1<<i) for i in range(length))
        assert lower[k]==len(upper)
    return lower


if __name__=='__main__':
    print('width,same_endpoint_code,forced_face,possible_marker_sizes_on_closed_cube')
    for L in range(1,15):
        fail='-'
        if L<=10:
            N=1<<L
            h=expansion(L)
            fail='|'.join(str(i) for i in range(1,N+1) if h[i]**5<N*N*i**3) or 'none'
            if L<=7:
                full=raw_rows(L,0,0)
                for x,word in enumerate(full):
                    assert {x^((1<<k)-1) for k in range(L+1)}<=constant_neighbors(x,L)
                    assert all(word>>y&1 for y in constant_neighbors(x,L))
        print(L,*fib(L),fail,sep=',')
