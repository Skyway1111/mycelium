from common import *
from tensors import nonsingular,rank_fast
from scipy.linalg import svdvals
from math import isqrt
import sys
def go(k):
    n=64;m=Mixer(n);N=1<<k;d=isqrt(N);base=0x3ca692d380000000
    u=np.arange(N,dtype=U)|U(base); s=syndrome(m,u,rows(n)[:16]).reshape(d,d)
    sign=(1-2*(s&1).astype(np.int8)).astype(np.float32)
    gram=sign@sign.T
    fourth=int(np.sum(gram.astype(np.float64)**2))
    bound=(99**2*N**2+100**2*fourth-1)//(100**2*fourth)
    del gram
    fp={p:nonsingular((sign%p).astype(np.uint16),p,True) for p in (3,5,17,257)}
    fullmod=[p for p,r in fp.items() if r==d]
    assert fullmod
    sv=svdvals(sign.astype(float),check_finite=False)
    ind=(s==s.ravel()[N//3])
    return dict(k=k,n=64,base=base,mask=rows(n)[0],fourth_moment=fourth,
                certified_r10_lower=bound,rank_Q=d,full_rank_primes=fullmod,rank_Fp={2:1,**fp},
                spectrum=sv.tolist(),**metrics(sv),planted_c16=dict(weight=int(ind.sum()),Q=rank_fast(ind)))
if __name__=='__main__':
    k=int(sys.argv[1]);save('largegrid_'+str(k),go(k))

