import json
from time import perf_counter
from pathlib import Path
from contractions import *

def slice_sum(n):
    s=(27*n+32)//64
    return sum(count(automaton(n,case=(overlap,carry))) for overlap in range(1<<(n//2-s)) for carry in (0,1))


def run(n):
    t=perf_counter()
    L=automaton(n,True)
    m=n//2
    D=minimize(L)
    size=count(D)
    assert size==count(L)
    f=(0x5a02d3b7 % (1<<(m-1))) | (1<<(m-2))
    mask1=0xc16c08a1 % (1<<m) | (1<<(m-1))
    if n<=24:
        _,l,h=labels(D,0,m,0,0,0)
        actual=int(bitsign(l*np.uint64(K2),f).sum())
    else:actual=None
    build=perf_counter()-t
    t=perf_counter()
    val=marginal(D,m//2,f)
    secs=perf_counter()-t
    if actual is not None: assert val==actual
    return dict(n=n,distinct=size,mask=hex(f),one_branch_sum=val,one_branch_seconds=secs,slice_sum=slice_sum(n),
                top_asymmetric_example=hex(mask1),raw_widths=[len(v) for v in L],min_widths=[len(v) for v in D],build_seconds=build)
if __name__=='__main__':
    for arg in sys.argv[1:]:
        n=int(arg)
        out=run(n)
        Path(f'union{n}.json').write_text(json.dumps(out,indent=1)+'\n')
        print(n,out['distinct'],out['one_branch_sum'],out['one_branch_seconds'],flush=True)
