"""Search a doubly stochastic law using spectral and two-step row-profile bounds."""
import numpy as np
from graph import relation,digit
from dual_fit import affine_projection
from periodic_proof import integer_kernel,HERE


def for_sizes(U,rho):
    n=len(U);D=U[0].sum();K=U/D;p=np.arange(1,n+1)[:,None]/n;q=p.T;cap=(p*q)**.625
    def top(M):return np.cumsum(np.sort(np.cumsum(np.sort(M,axis=1)[:,::-1],axis=1),axis=0)[::-1],axis=0)
    U1=top(K)/n;mu=np.minimum(np.minimum(U1,U1.T),p*q+rho*np.sqrt(p*q*(1-p)*(1-q)))
    code=K@K;diag=np.diag(code).copy();np.fill_diagonal(code,0);rr=np.c_[diag,diag[:,None]+np.cumsum(np.sort(code,axis=1)[:,::-1][:,:-1],axis=1)]
    C=np.diag(np.cumsum(np.sort(rr,axis=0)[::-1],axis=0))/n
    var=np.maximum(0,C-np.ravel(p)**2);cov=p*q+np.sqrt(var[:,None]*q*(1-q));mu=np.minimum(mu,np.minimum(cov,cov.T))
    err=mu-cap;return (np.sum(err>1e-10),err.max())


def find(L,a,b):
    from scipy.linalg import eigh,eigvalsh
    n=1<<L;A=relation(L,digit(a,L),digit(b,L));P=affine_projection(A);B=A.astype(float)
    for _ in range(100):B/=B.sum(1,keepdims=True);B/=B.sum(0)
    best=None
    for factor in (.88,1.,1.15,1.4):
        T=P(B);Umax=np.maximum(1.001/A.sum(1,keepdims=True),1.001/A.sum(0))*factor;acc=np.zeros_like(T)
        for it in range(301):
            if it%75==0:
                U=integer_kernel(T,A);rho=max(abs(eigvalsh(U/U[0].sum()-1/n)))+.0002;cnt,worst=for_sizes(U,rho)
                if best is None or (cnt,worst)<best[:2]:best=(cnt,worst,rho, U.copy());print(L,a,b,factor,it,cnt,worst,rho,flush=True)
                if cnt==0:
                    np.savez_compressed(HERE/'tmp'/f'weak-{L}-{a}-{b}.npz',U=U);return
            G=np.minimum(T,0)+np.maximum(T-Umax,0)
            for sign in (1,-1):
                V,Z=eigh(sign*(T-1/n),subset_by_value=(.46,np.inf),check_finite=False);G+=sign*(Z*(V-.46))@Z.T
            step=P(T-G)-T;acc=.48*acc+step;T+=.78*acc
    np.savez_compressed(HERE/'tmp'/f'weak-{L}-{a}-{b}.npz',U=best[-1]);print('best',best[:3],flush=True)

if __name__=='__main__':
    import sys
    find(int(sys.argv[1]),sys.argv[2],sys.argv[3])
