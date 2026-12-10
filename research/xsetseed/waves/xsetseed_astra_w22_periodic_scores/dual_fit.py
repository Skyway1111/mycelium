"""Search for a physical Markov kernel sandwiched by a product noise operator."""
from itertools import product
import numpy as np
from graph import relation,digit

def comparison(L,groups):
    x=np.arange(1<<L);z=x[:,None]^x;H=np.ones(z.shape,dtype=float)
    for g in groups:
        q=1<<g.bit_count();lam={2:.6,4:.54,8:.48,16:.425}[q]
        H*=((z&g)==0)*lam+(1-lam)/q
    return H

def groups_for(L,offset,size):
    bins=[((1<<min(offset,L))-1)] if offset else []
    for i in range(offset,L,size):bins.append(((1<<min(size,L-i))-1)<<i)
    return bins

def affine_projection(A):
    n=len(A);deg=A.sum(1);B=np.diag(deg)+A
    from scipy.linalg import cho_factor,cho_solve
    factor=cho_factor(B)
    def project(M):
        T=A*((M+M.T)/2);lam=cho_solve(factor,1-T.sum(1));return T+A*(lam[None,:]+lam[:,None])
    return project

def seek(L,s,t,groups,iters=120,margin=.012):
    from scipy.linalg import eigh
    n=1<<L;A=relation(L,s,t);H=comparison(L,groups);P=affine_projection(A);J=np.ones((n,n))/n
    W=(1-margin)*H+margin*J;T=P(A/A.sum(1,keepdims=True));best=1e9
    def neg(X):
        vals,U=eigh(X,driver='evr',subset_by_value=(-np.inf,-1e-10),check_finite=False)
        return (U*vals)@U.T,vals.min(initial=0)
    for i in range(iters):
        U,m=neg(W-T+J);V,r=neg(W+T);vi=min(m,r,T.min())
        if -vi<best:best,res=-vi,T.copy()
        if -vi<1e-8:break
        grad=P(T+U-V-np.minimum(T,0)*2)-T
        if i==0:acc=grad
        else:acc=.65*acc+grad
        T+=.70*acc
    Tu=res
    from scipy.linalg import eigvalsh
    ev=eigvalsh(Tu-J,H,check_finite=False);return best,max(-ev[0],ev[-1]),Tu,H

if __name__=='__main__':
    import sys
    L=int(sys.argv[1]);steps=int(sys.argv[2]) if len(sys.argv)>2 else 100
    for a,b in [('0001','0010'),('01','001'),('001','010'),('0','01')]:
        for size in (2,3,4):
            groups=groups_for(L,0,size);r,rho,*_=seek(L,digit(a,L),digit(b,L),groups,steps)
            print(L,a,b,groups,round(r,7),round(rho,7),flush=True)
