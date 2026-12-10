from common import *
from tensors import rank_fast,cut,orderpeak
from ctypes import CDLL,c_int,c_bool,c_void_p
from pathlib import Path
from itertools import combinations
from functools import lru_cache
import sys

lib=CDLL(str(Path(__file__).resolve().with_name('minors.so')))
lib.minor.argtypes=[c_void_p,c_int,c_int,c_int,c_int,c_bool]
def go(n,c):
    m=Mixer(n); u=np.arange(1<<n,dtype=U);sc=syndrome(m,u,rows(n))
    f=(((sc^sc[sc.size//3])&((1<<c)-1))==0).astype(np.uint8)
    half=n//2; b=half if n<=16 else 6; q=min(half,b+1)
    allbits=(1<<n)-1
    def trim(s,k):
        while s.bit_count()>k: s^=1<<(s.bit_length()-1)
        return s
    vals={}; seen={}; counts={}
    for js in combinations(range(n-1),half):
        S=sum(1<<j for j in js)
        row=trim(S,b); col=trim(allbits^S,q);key=(row,col)
        if key not in seen:
            seen[key]=lib.minor(f.ctypes.data,n,S,b,q,n<=16)
        v=seen[key];counts[v]=counts.get(v,0)+1
        if n<=16: vals[S]=v
    lower=min(counts); record={'n':n,'c':c,'minor_shape':[1<<b,1<<q],'different_minors':len(seen),
                               'balanced_cut_modular_rank_histogram':counts,'certified_every_order_lower':lower}
    if n<=16:
        best=1<<half; winning=next(iter(vals))
        for s,v in sorted(vals.items(),key=lambda p:p[1]):
            if v>=best: break
            actual=rank_fast(cut(f,n,s))
            assert actual>=v
            if actual<best: best=actual;winning=s
        order=[j for j in range(n) if winning>>j&1]+[j for j in range(n) if not winning>>j&1]
        peak=orderpeak(f,n,order)['peak']
        record.update(balanced_minimum_Q=best,certified_every_order_lower=best,order_upper=peak,order=order,
                      exact_optimum=best if peak==best else None)
    return record

if __name__=='__main__':
    n=int(sys.argv[1])
    data=[]
    for c in map(int,sys.argv[2:]):
        data.append(go(n,c));save('allcuts_'+str(n),data)
        print(data[-1],flush=True)

