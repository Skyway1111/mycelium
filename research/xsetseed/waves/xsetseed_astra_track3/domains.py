from common import *
from scipy.optimize import linprog
from scipy.linalg import qr
from flint import fmpq_mat
from math import gcd
from functools import reduce
import argparse

def degree_stats(f):
    n=f.size.bit_length()-1
    a=mobius(f.astype(np.int64))
    weights=wt(n)
    groups={}
    for p in (0,2,3,5,17,257,4,16,256):
        nz=(a%p if p else a)!=0
        groups[p]=dict(degree=int(weights[nz].max(initial=0)),monomials=int(nz.sum()))
    h=walsh(1-2*f.astype(np.int64))
    e=np.bincount(weights,weights=(h/f.size)**2)
    return dict(degree=groups,walsh_energy_by_degree=e.tolist(),
                l2_degree_10=int(np.searchsorted(np.cumsum(e),.99)),
                l2_degree_33=int(np.searchsorted(np.cumsum(e),1-1/9)))

def mahal(a, q):
    # R_h[i] = (E-1)^(2^h) acting on the input; squaring builds sparse coefficients.
    n=a.size.bit_length()-1
    kernels=[{0:(-1)%q,1:1}]
    for _ in range(1,n):
        b={}
        for i,x in kernels[-1].items():
            for j,y in kernels[-1].items():
                b[i+j]=(b.get(i+j,0)+x*y)%q
        kernels.append({i:x for i,x in b.items() if x})
    a=a.astype(np.int64)
    for i in reversed(range(n)):
        h=1<<i
        z=a.reshape(-1,2*h)
        c=sum(v*z[:,k:k+h] for k,v in kernels[i].items())%q
        z[:,h:]=c
    return a

def threshold(f):
    n=f.size.bit_length()-1
    inputs=np.arange(f.size,dtype=np.uint32)
    H=(1-2*(np.bitwise_count(inputs[:,None]&inputs)&1).astype(np.int32))
    z=H*(1-2*f.astype(np.int32))[:,None]
    weights=wt(n)
    def dual_cert(V):
        C=np.vstack([V.T,np.ones(f.size,dtype=np.int32)])
        rhs=[0]*(len(C)-1)+[1]
        sol=linprog(np.zeros(f.size),A_eq=C,b_eq=rhs,method='highs')
        idx=np.flatnonzero(sol.x>1e-8)
        D=C[:,idx]
        piv=qr(D.T.astype(float),pivoting=True,mode='economic')[2][:len(idx)]
        Y=fmpq_mat(D[piv].tolist()).solve(fmpq_mat([[rhs[i]] for i in piv]))
        assert fmpq_mat(D.tolist())*Y==fmpq_mat([[v] for v in rhs]) and min(Y.entries())>0
        return [[int(j),str(a)] for j,a in zip(idx,Y.entries())]
    for d in range(n+1):
        mask=weights<=d
        v=z[:,mask]
        lp=linprog(np.zeros(v.shape[1]),A_ub=-v,b_ub=-np.ones(f.size),bounds=(None,None))
        if not lp.success: continue
        ints=np.rint(lp.x*10**7).astype(np.int64)
        assert int((v@ints).min())>0
        divisor=reduce(gcd,map(int,ints))
        cert=[[int(j),int(a//divisor)] for j,a in zip(inputs[mask],ints) if a]
        return dict(degree=d,integer_walsh_weights=cert,dual_previous=dual_cert(z[:,weights<d]) if d else [])
    raise RuntimeError()

def harmonic(m, f, seed):
    n=m.n; N=f.size
    i=np.arange(N,dtype=np.uint32)
    # Parent removes highest binary digit, corresponding to a shorter 2-adic prefix.
    high=1<<np.maximum(0,np.frexp(i)[1]-1)
    coeff=f.astype(int)-f[np.maximum(0,i.astype(int)-high)]
    coeff[0]=f[0]
    mah={}
    for p in (2,4,16):
        a=mahal(f,p)
        if p==2: assert np.array_equal(a,mobius(f,True))
        nz=np.flatnonzero(a)
        mah[p]=[len(nz),int(nz[-1]) if len(nz) else -1]
    sign=1-2*f.astype(np.int64)
    def energy(y):
        q=np.abs(y)**2
        s=np.sort(q)[::-1]
        return [int(np.sum(q>1e-16*s[0])),int(np.searchsorted(np.cumsum(s),.99*np.sum(s))+1)]
    # Haar on the least-significant-bit trie: differences of sums over child classes.
    sums=sign.copy()
    haar=[]
    for h in reversed(range(n)):
        j=1<<h
        haar.extend(((sums[:j]-sums[j:])/(2**((n-h)/2))).tolist())
        sums=sums[:j]+sums[j:]
    haar.append(sums[0]/np.sqrt(N))
    return dict(van_der_put=int(np.count_nonzero(coeff)),mahler_nnz_highest=mah,
                haar=energy(haar),walsh=energy(walsh(sign)),dft=energy(np.fft.fft(sign)))

def basis_test(m):
    n=m.n; N=1<<n
    us=np.arange(N,dtype=U); zz=m.mix(us)
    rng=random.Random(BASE+n)
    out=[]
    for mask in [1,1<<(n-1),(1<<n)-1,rng.randrange(N)]:
        ch=1-2*(np.bitwise_count(us&U(mask))&1).astype(np.int32)
        spec=np.abs(np.fft.fft(ch))/N
        nz=spec>1e-13
        exact=1<<(mask.bit_length()-1) if mask else 1
        allowed = ((np.arange(N) % (1 << (n-mask.bit_length()+1))) == (1 << (n-mask.bit_length()))) if mask else (np.arange(N)==0)
        assert int(allowed.sum())==exact and np.max(spec[~allowed],initial=0)<1e-12
        sort=np.sort(spec**2)[::-1]
        out.append([mask,exact,int(np.searchsorted(np.cumsum(sort),.99)+1)])
    occ=[]
    for ell in range(n+1):
        # N complementary row/column blocks at each level. Rank = number of permutation ones.
        idx=((zz>>(n-ell))<<(n-ell)) | (us>>ell)
        counts=np.bincount(idx.astype(int),minlength=N)
        occ.append([int(counts.max()),int(np.count_nonzero(counts)),float(np.mean(counts**2))])
    return dict(transition=out,permutation_complementary_blocks=occ)

def run(quick):
    data=[]
    for n in ([8] if quick else [8,12,16,20,64]):
        m=Mixer(n)
        k=n if n<64 else 20
        u=np.arange(1<<k,dtype=U) | U((0x3ca692d3abf08934>>k)<<k if n==64 else 0)
        s=syndrome(m,u,rows(n)); x=m.mix(u); h=m.mix((u+m.g)&m.mask)
        fs={'paired_low':(x^h)&1,'dense_row':s&1,
            'c4':((s^s[len(s)//3])&15)==0,
            'c16':((s^s[len(s)//3])&((1<<min(n,16))-1))==0}
        record=dict(n=n,k=k,base=hex(int(u[0])),observables={})
        if n<=16: record['basis']=basis_test(m)
        for name,f in fs.items():
            f=f.astype(np.uint8)
            z=degree_stats(f)
            if n<=16: z['harmonic']=harmonic(m,f,BASE)
            if n==8: z['threshold']=threshold(f)
            record['observables'][name]=z
        data.append(record)
        print(n,flush=True)
    save('domains',data)

if __name__=='__main__':
    import sys
    run('--quick' in sys.argv)

