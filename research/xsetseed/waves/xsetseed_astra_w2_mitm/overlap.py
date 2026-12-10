from common import *
from spectra import syndrome
import time
def run(n,r,mode):
    m=Model(n); p=n//2; N=1<<n;D=1<<r
    # Exact tag condition i = 2 b mod D leaves a single representation for every seed.
    start=time.perf_counter(); flags=np.zeros(N,np.uint8);found=[];tagged=0
    plant=np.array([m.target],np.uint64);t=int(syndrome(m,plant,mode)[0])
    for b in range(1<<(n-p)):
        i=2*b&(D-1)
        low=np.arange(1<<p,dtype=np.uint64)
        z=(low+((b+i)<<p))&m.m
        flags[z]+=1;tagged+=len(z)
        s=syndrome(m,z,mode)
        found+=z[s==t].tolist()
    tm=time.perf_counter()-start
    assert np.all(flags==1)
    direct=np.arange(N,dtype=np.uint64);start=time.perf_counter()
    brute=direct[syndrome(m,direct,mode)==t].tolist()
    tb=time.perf_counter()-start
    assert sorted(found)==brute
    return dict(n=n,mode=mode,r=r,planted_parameter=m.target,raw=N*D,tagged=tagged,solutions=brute,tag_sec=tm,direct_sec=tb)
if __name__=='__main__':dump('overlap.jsonl',[run(n,r,m) for n in (12,16,20) for r in (2,4) for m in ('u','y','xH')])
