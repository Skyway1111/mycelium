"""Cut rank of a two-branch signed, physical-language indicator."""
import ctypes
import json
import os
from pathlib import Path
from time import perf_counter
import numpy as np
from contractions import *

def counts(A):
    # Multiplicities of distinct nonzero rows up to sign, sufficient for exact singular values.
    live=A[np.any(A,axis=1)]
    unit=live[np.arange(len(live)),np.argmax(live!=0,axis=1)]
    R,mult=np.unique(np.ascontiguousarray(live*unit[:,None]),axis=0,return_counts=True)
    return R,mult


def integer_nullity(W,p=65521):
    # Independent modular nullvectors which also lift to exact integer relations.
    A=W.astype(I).copy()%p
    rows,cols=A.shape
    piv=[]
    for j in range(cols):
        r=len(piv)
        live=np.flatnonzero(A[r:,j])
        if not len(live):continue
        at=r+live[0]
        A[[r,at]]=A[[at,r]]
        A[r]=A[r]*pow(int(A[r,j]),-1,p)%p
        val=A[:,j].copy()
        val[r]=0
        A[:,j:]=(A[:,j:]-val[:,None]*A[r,j:])%p
        piv.append(j)
        if len(piv)==rows:break
    free=[i for i in range(cols) if i not in piv]
    V=np.zeros((cols,len(free)),dtype=I)
    V[free,np.arange(len(free))]=1
    V[piv]=(-A[:len(piv),free])%p
    pairs=np.zeros(len(free),dtype=bool)
    for denom in [1,2,3,4,6,8,12,16,24,32,48,64,96]:
        js=np.flatnonzero(~pairs)
        if not len(js):break
        Z=(denom*V[:,js]+p//2)%p-p//2
        pairs[js]=np.all(W.astype(I)@Z==0,axis=0)
    return int(pairs.sum()),len(piv)


def test(n):
    m=n//2
    d=json.loads(Path(f'contraction{n}.json').read_text())
    L=automaton(n,n<64)
    fixed=d['fixed']
    st,l,h=start(n,L,fixed)
    _,w,v=labels(L,fixed,m,st,l,h)
    u=(w>>fixed).astype(I);vfree=(v>>fixed).astype(I)
    j=(m-fixed)//2
    A=np.zeros((1<<(2*j),1<<(2*(m-fixed-j))),dtype=np.int8)
    row=u% (1<<j)+(vfree% (1<<j)<<j)
    col=(u>>j)+((vfree>>j)<<(m-fixed-j))
    sig=bitsign(w*np.uint64(K2),int(d['alpha'],16))*bitsign(v*np.uint64(K2),int(d['beta'],16))
    A[row,col]=sig
    assert int(A.sum())==d['mixed_character']
    R,rm=counts(A)
    C,cm=counts(R.T)
    # Column canonicalization may flip a whole column. Column signs preserve singular values.
    W=C.T
    fl=ctypes.CDLL(str(Path('rank.so').resolve()))
    fl.rank5.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_int]
    U=np.ascontiguousarray(W,dtype=np.int8)
    t=perf_counter()
    mp={str(p):fl.rank5(U.ctypes.data,*U.shape,p) for p in (3,65521)}
    T=U*np.sqrt(rm)[:,None]*np.sqrt(cm)[None,:]
    sv=np.linalg.svd(T,compute_uv=False)
    assert abs(np.dot(sv,sv)-len(w))<0.01
    rk={str(e):int(np.searchsorted(np.cumsum(sv**2),(1-e*e)*len(w))+1) for e in (.5,.1,.01)}
    # A posteriori real-rank upper bound from each support pattern: sum of individual ranks
    # is unnecessary when modular lower and structural upper coincide.
    rng=np.random.default_rng(62190+n)
    chosen=max(1,rk['0.1']//2)
    G=rng.standard_normal((T.shape[1],chosen))
    Q=np.linalg.qr(T@G,mode='reduced')[0]
    error=float(np.sqrt(max(0,1-float(np.sum((Q.T@T)**2))/len(w))))
    w=U if U.shape[1]<=U.shape[0] else U.T
    null,mod=integer_nullity(w)
    assert mod==mp['65521']
    upper=min(U.shape)-null
    if os.environ.get('EXACT_RANK'):
        from flint import fmpz_mat
        exact=fmpz_mat(*U.shape,U.ravel().tolist()).rank()
        assert mod<=exact<=upper
        upper=exact
    return dict(n=n,fixed=fixed,shape=list(A.shape),distinct_row_col=list(U.shape),ranks=mp,
                real_upper=upper,integer_nullvectors=null,approx=rk,gaussian_dimension=chosen,gaussian_error=error,rank_seconds=perf_counter()-t)


if __name__=='__main__':
    for arg in sys.argv[1:]:
        n=int(arg)
        o=test(n)
        Path(f'rank{n}.json').write_text(json.dumps(o,indent=1)+'\n')
        print(o,flush=True)
