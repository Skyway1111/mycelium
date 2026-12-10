import numpy as np
from time import monotonic
from pathlib import Path
m,w=np.unique(np.fromfile('patterns_24.bin',dtype=np.uint64),return_counts=True)
A=(m[:,None]>>np.arange(64,dtype=np.uint64)&1).astype(np.float32);P=A
freq=(w/w.sum()).astype(np.float32)
start=monotonic()
for j in range(121):
    for _ in range(2 if j else 15):
        P/=P.sum(1)[:,None];P/=64*(freq@P)
    P/=P.sum(1)[:,None]
    if j%4==0:
        u=P-1/64
        cov=(u.T*freq)@u*64
        ev,v=np.linalg.eigh(cov)
        if j%12==0:print(j,ev[-5:]**.5,monotonic()-start,flush=True)
        if ev[-1]<.28**2:break
    vec=v[:,-1]
    P*=np.exp(-1.5*(P@vec)[:,None]*vec)
# Round the supported transport. The artifact stores unsigned 16-bit masses
# for nonzero edge positions in canonical order.
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow
import zlib
P=P.astype(float)
nrow=len(m); nx=sum(w); ny=64;Q=16384
for _ in range(35):
    P/=P.sum(1)[:,None];P/=ny*((w/nx)@P)
M=np.floor(P*(Q*w[:,None])).astype(np.int32)
a=Q*w-M.sum(1);b=Q*nx//ny-M.sum(0)
assert min(a)>=0 and min(b)>=0
rr,cc=np.where(P>0);t=nrow+ny+1
ii=np.r_[np.zeros(nrow,dtype=int),rr+1,np.arange(ny)+1+nrow]
jj=np.r_[np.arange(nrow)+1,cc+1+nrow,np.full(ny,t,dtype=int)]
cap=np.r_[a,np.full(len(rr),64),b]
flow=maximum_flow(csr_matrix((cap,(ii,jj)),shape=(t+1,t+1)),0,t)
assert flow.flow_value==sum(a)
M+=flow.flow[1:1+nrow,1+nrow:t].toarray()
assert np.all(M.sum(1)==Q*w) and np.all(M.sum(0)==Q*nx//ny)
assert M.min()>=0 and M.max()<65536
Path('coupling_24.zlib').write_bytes(zlib.compress(M[rr,cc].astype('<u2').tobytes()))
print('rounded',Q,len(rr),flush=True)
