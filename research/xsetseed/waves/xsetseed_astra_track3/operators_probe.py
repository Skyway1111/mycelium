from common import *
from scipy.linalg import svdvals
from math import isqrt
def hadamard(x):
    n=x.size.bit_length()-1; z=x.copy()
    for i in range(n):
        t=z.reshape(-1,2,1<<i); left=t[:,0].copy()
        t[:,0]+=t[:,1];t[:,1]=left-t[:,1]
    return z

def energy(x):
    s=np.sort(np.abs(x)**2)[::-1]
    return int(np.searchsorted(np.cumsum(s),s.sum()*.99)+1)
def go(n):
    m=Mixer(n);N=1<<n;d=isqrt(N)
    u=np.arange(N,dtype=U);f=m.mix(u)
    rng=random.Random(BASE+n)
    sample=list(range(N)) if n==8 else [0,1,N//2,N-1]+rng.sample(range(1,N-1),28)
    cols=[]
    for mask in sample:
        wc=1-2*(np.bitwise_count(f&U(mask))&1).astype(np.int32)
        fc=np.exp(2j*np.pi*((f*U(mask))&m.mask)/N)
        fw=hadamard(wc)
        cols.append(dict(index=mask,walsh_exact_nnz=int(np.count_nonzero(fw)),walsh99=energy(fw),cyclic99=energy(np.fft.fft(fc))))
    # Fixed interior dyadic blocks at the middle complementary level. No DC row or column.
    blocks=[]
    for i,j in [(1,2),(d//2,d//3),(d-2,d-1)]:
        S=[];Uxy=[]
        for mask in range(j*d,(j+1)*d):
            wf=1-2*(np.bitwise_count(f&U(mask))&1).astype(np.int32)
            w=1-2*(np.bitwise_count(u&U(mask))&1).astype(np.int32)
            sl=slice(i*d,(i+1)*d)
            S.append(hadamard(wf)[sl]/N)
            Uxy.append(np.fft.fft(w)[sl]/N)
        def desc(A):
            t=svdvals(np.array(A));return dict(**metrics(t),norm=float(np.linalg.norm(t)),singular_values=t.tolist())
        blocks.append(dict(row=i,column=j,walsh_conjugated=desc(S),mixed_basis=desc(Uxy)))
    return dict(n=n,samples=cols,blocks=blocks)
if __name__=='__main__':
    save('operator',[go(n) for n in [8,12,16]])

