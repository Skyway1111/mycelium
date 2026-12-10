"""Exact finite-block hypercontractive comparison and rectangle laws on periodic digits."""
from argparse import ArgumentParser
from fractions import Fraction as Q
from math import isqrt
from pathlib import Path
import numpy as np
from graph import digit,relation

HERE=Path(__file__).resolve().parent

def integer_kernel(K,allowed,scale=1<<15):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_flow
    n=len(K);P=np.where(allowed,np.maximum(K,1e-9),0.)
    for _ in range(180):P/=P.sum(1,keepdims=True);P/=P.sum(0,keepdims=True)
    U=np.floor(P*scale).astype(np.int64);dl=scale-U.sum(1);dr=scale-U.sum(0);assert min(dl)>=0 and min(dr)>=0
    flow=np.zeros((2*n+2,2*n+2),dtype=np.int64);flow[0,1:n+1]=dl;flow[1:n+1,n+1:2*n+1]=allowed*max(1,dl.max());flow[n+1:2*n+1,-1]=dr
    now=maximum_flow(csr_matrix(flow),0,2*n+1);assert now.flow_value==dl.sum();U+=now.flow.toarray()[1:n+1,n+1:2*n+1];U+=U.T.copy()
    validate(U,allowed);return U


def validate(U,A):
    assert U.dtype.kind in 'iu' and np.all(U>=0) and not U[~A].any() and np.array_equal(U,U.T)
    d=int(U[0].sum());assert d>0 and np.all(U.sum(1)==d);return d


def comparator(L,mode):
    from dual_models import mix
    n=1<<L;num=None;den=1
    for groups,p in mix(L,mode):
        z=p[:,None]^p;mat=np.ones((n,n),dtype=np.int64);dm=1
        for mask in groups:
            if mask.bit_count()==2:mat*=np.where((z&mask)==0,131,23);dm*=200
            else:assert mask.bit_count()==1;mat*=np.where((z&mask)==0,4,1);dm*=5
        if num is None:num=mat;den=dm
        else:
            from math import lcm
            m=lcm(den,dm);num=num*(m//den)+mat*(m//dm);den=m
    return num,den*len(mix(L,mode))


def matrices(L,mode,U):
    K,d=comparator(L,mode);n=len(K);s=int(U[0].sum());Q0=d*s*n
    # Rank-one compensation is exact because the stochastic law and H preserve constants.
    for sign in (1,-1):yield K.astype(object)*(s*n)+sign*U.astype(object)*(d*n)+(d*s if sign==-1 else 0),Q0


def chol_witness(num,den):
    from scipy.linalg import eigvalsh,cholesky
    M=num.astype(float)/den;mine=eigvalsh(M,subset_by_index=[0,0])[0];assert mine>0,mine
    for k in (19,21,23,25):
        C=np.rint(cholesky(M-.55*mine*np.eye(len(M)),lower=True)*(1<<k)).astype(np.int64)
        if psd(num,den,k,C):return k,C
    raise ValueError('increase factor precision')


def psd(num,den,k,C):
    n=len(C);assert C.shape==num.shape and C.dtype.kind in 'iu' and n*int(np.abs(C).max())**2<1<<63
    R=((num*(1<<(2*k)))//den).astype(np.int64)-C@C.T
    assert np.array_equal(R,R.T) and n*int(np.abs(R).max())<1<<63
    return bool(np.all(2*R.diagonal()>=np.abs(R).sum(1)+n))


def polynomial(q,l,d):
    from math import comb
    def mul(a,b):return np.convolve(a,b)
    def power(a,n):
        v=np.array([1],dtype=object)
        for _ in range(n):v=mul(v,a)
        return v
    for k in range(1,q):
        def P(j):return np.array([q]+[k*comb(j,i) for i in range(1,j+1)],dtype=object)
        coeff=q**3*d**4*power(P(8),5)-power(q*l*P(10)+(d-l)*power(P(5),2),4)
        assert min(coeff)>=0


def strong(L,a,b,make=False):
    fname=HERE/f'kernel-{L}-{a}-{b}.npz';A=relation(L,digit(a,L),digit(b,L))
    if make:
        with np.load(HERE/'tmp'/f'dual-{L}-{a}-{b}.npz') as f:mode=int(f['mode']);U=integer_kernel(f['K'],A)
        (k1,C1),(k2,C2)=[chol_witness(m,d) for m,d in matrices(L,mode,U)]
        np.savez_compressed(fname,U=U.astype(np.int32),mode=mode,k1=k1,C1=C1.astype(np.int32),k2=k2,C2=C2.astype(np.int32))
    with np.load(fname) as f:
        U=f['U'].astype(np.int64);mode=int(f['mode']);d=validate(U,A);polynomial(2,3,5);polynomial(4,27,50)
        for i,(num,den) in enumerate(matrices(L,mode,U),1):assert psd(num,den,int(f[f'k{i}']),f[f'C{i}'].astype(np.int64))
        return (L,a,b,mode,d,np.count_nonzero(U))


def weak(L,a,b,make=False):
    n=1<<L;A=relation(L,digit(a,L),digit(b,L));fname=HERE/f'weak-{L}-{a}-{b}.npz'
    if make:
        import dual_fit as fit
        fit.comparison=lambda L,g:.465*np.eye(n)+.535/n
        candidate=HERE/'tmp'/f'weak-{L}-{a}-{b}.npz'
        if candidate.exists():
            with np.load(candidate) as stored:U=stored['U']
        else:
            _,_,T,_=fit.seek(L,digit(a,L),digit(b,L),[],150,margin=0);U=integer_kernel(T,A)
        d=validate(U,A)
        from scipy.linalg import eigvalsh
        rho=float(max(abs(eigvalsh(U/d-np.ones((n,n))/n))))
        cap=(int(100000*rho)+20);C=U.astype(object)*100000;Q0=d*100000*n
        data={}
        for i,sign in enumerate((1,-1)):
            num=cap*d*n*np.eye(n,dtype='int64').astype(object)+sign*(C*n-d*100000);k,R=chol_witness(num,Q0);data[f'k{i}']=k;data[f'C{i}']=R.astype('int32')
        np.savez_compressed(fname,U=U.astype('int32'),rho=cap,**data)
    with np.load(fname) as f:
        U=f['U'].astype(np.int64);d=validate(U,A);cap=int(f['rho'])
        if 'square_method' in f:
            from integer_spectrum import certifies
            assert certifies(U,cap) is not None
        else:
            C=U.astype(object)*100000;Q0=d*100000*n
            for i,sign in enumerate((1,-1)):
                num=cap*d*n*np.eye(n,dtype='int64').astype(object)+sign*(C*n-d*100000)
                assert psd(num,Q0,int(f[f'k{i}']),f[f'C{i}'].astype(np.int64))
        # Integer mass upper bounds from sorted rows and the centered spectral inequality.
        profile=np.cumsum(np.sort(U,axis=1)[:,::-1],axis=1);upper=np.cumsum(np.sort(profile,axis=0)[::-1],axis=0)
        from integer_spectrum import square as exact_square
        code=exact_square(U);diagonal=np.diag(code).copy();np.fill_diagonal(code,0)
        byrow=np.c_[diagonal,diagonal[:,None]+np.cumsum(np.sort(code,axis=1)[:,::-1][:,:-1],axis=1)]
        square=np.diag(np.cumsum(np.sort(byrow,axis=0)[::-1],axis=0)).copy()
        if 'shared_penalties' in f:
            from square_profile import shared_upper
            np.fill_diagonal(code,diagonal)
            for vec in f['shared_penalties']:
                p=vec.astype(np.int64);assert p.shape==(n,) and np.max(np.abs(p))<1<<36
                square=np.minimum(square,shared_upper(code,p))
        if 'profile_sizes' in f:
            from square_profile import upper as profile_upper
            np.fill_diagonal(code,diagonal)
            for size,vec in zip(f['profile_sizes'],f['penalties']):
                k=int(size);p=vec.astype(np.int64);assert p.shape==(n,) and np.max(np.abs(p))<1<<36
                square[k-1]=min(square[k-1],profile_upper(code,k,p)[0])
        failures=[]
        for i in range(1,n+1):
            for j in range(i,n+1):
                rad=i*j*(n-i)*(n-j);sr=isqrt(rad*(d*cap)**2);h=(i*j*d*100000+sr)//(100000*n)
                for size,other in ((i,j),(j,i)):
                    var=n*int(square[size-1])-(size*d)**2
                    if size<n:
                        var=min(var,n*int(square[n-size-1])-((n-size)*d)**2)
                    h=min(h,(size*other*d+isqrt(max(0,var)*other*(n-other)))//n)
                h=min(h,int(upper[i-1,j-1]),int(upper[j-1,i-1]),i*d)
                if h**8*n*n>d**8*(i*j)**5:failures.append((i,j))
        return (L,a,b,cap,d,len(failures),failures)

if __name__=='__main__':
    p=ArgumentParser();p.add_argument('kind',choices=['weak','strong']);p.add_argument('L',type=int);p.add_argument('a');p.add_argument('b');p.add_argument('--make',action='store_true');args=p.parse_args()
    print((strong if args.kind=='strong' else weak)(args.L,args.a,args.b,args.make))
