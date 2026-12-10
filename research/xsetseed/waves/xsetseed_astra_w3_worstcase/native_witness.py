"""Exact lower bound for a native zero-output window witness. Integer NTT cross-correlation."""
from collections import Counter
import json
import numpy as np
K1=0xbf58476d1ce4e5b9; K2=0x94d049bb133111eb; G=0x9e3779b97f4a7c15
n=64; k=18; N=1<<k; mod=998244353
z,p,q,dt,D=0x54a,0x548,0x4,0x2ca,0x9e3779b8af1b4e65
def ntt(a,rev=False):
    a=np.array(a,dtype=np.int64)[perm].copy()
    h=1
    while h<N:
        w=pow(3,(mod-1)//(2*h),mod)
        if rev:w=pow(w,-1,mod)
        rot=np.array([pow(w,i,mod) for i in range(h)],dtype=np.int64)
        view=a.reshape(-1,2*h); lo=view[:,:h].copy();hi=(view[:,h:]*rot)%mod
        view[:,:h]=(lo+hi)%mod;view[:,h:]=(lo-hi)%mod;h*=2
    return a*pow(N,-1,mod)%mod if rev else a
X=np.arange(N,dtype=np.int64)
perm=np.zeros(N,dtype=np.int64)
for i in range(k):perm|=((X>>i)&1)<<(k-i-1)
top_values=(z-dt)//2
assert top_values>=0 and top_values&~z==0
dy=(dt<<46)+((z-2*p)<<19)+(z//256-2*q)
assert (K1*D-dy)%2**64==0 and abs(D-G)<2**35-1
# In the top window Y=w. Every lower prescribed Y bit has its corresponding shifted
# source prescribed as well. Thus all 12 conditions fix literal w bits.
lowfixed=z.bit_count()+(z>>8).bit_count()
wt=X[(X&z)==top_values];S=np.zeros(N,dtype=np.int64);S[(-K2%N*wt)%N]=1
fft=ntt(S); dx=(K2*dt)%N
masks=X^((X+dx)%N); hits=Counter(masks.tolist())
results=[]
# Bits 6..15 occur below the second window and above the fixed low bits 0,2.
hints=np.array([((K2*(i<<6))%(1<<64))>>46 for i in range(1024)],dtype=np.int64)
hist=np.bincount((-hints)%N,minlength=N)
shift_fft=ntt(hist)
for tau,cnt in hits.most_common(8):
    valid=(masks==tau)
    overlap=ntt(fft*ntt(valid)%mod,True)
    assert overlap.sum()==len(wt)*cnt
    for c in (0,1,19,87777):
        assert overlap[c]==sum(valid[(K2%N*wt+c)%N])
    minimum=np.minimum(overlap,np.roll(overlap,-1))
    certified=ntt(shift_fft*ntt(minimum)%mod,True)
    assert max(certified)<=1024*len(wt) and certified.sum()==1024*minimum.sum()
    for c in (0,19,87777):assert certified[c]==sum(minimum[(c+hints)%N])
    lo=int(certified.min())
    results.append(dict(tau=hex(tau<<(64-k)),min_block_choices=lo,max_high_choices=int(overlap.max()),
               lower=lo*(1<<(64-k-lowfixed-10)),weight=tau.bit_count()))
print(json.dumps(dict(D=hex(D),delta_x=hex(dx<<46),low_fixed=lowfixed,top_fixed=z.bit_count(),targets=results),indent=2))
