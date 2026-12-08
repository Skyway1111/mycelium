"""Walsh tests for hypercontractive carry laws on a full finite block."""
import numpy as np
from graph import digit,relation
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.sparse import csr_matrix


def fwht(x):
    x=x.copy();n=x.shape[0];r=1
    while r<n:
        a=x.reshape(-1,2,r,*x.shape[1:]);u=a[:,0].copy();v=a[:,1].copy();a[:,0]=u+v;a[:,1]=u-v;r*=2
    return x


def walsh(x):return fwht(fwht(x).T).T/len(x)

def law(L,s,t):
    n=1<<L;x=np.arange(n);I=np.eye(n)
    def fi(h):return walsh((I[(x+h)%n]+I[(x+h+1)%n])/2)
    return fi(s)*fi(t)


def experiment(L,s,t):
    op=law(L,s,t);n=1<<L;words=range(n);A=relation(L,s,t);T=A.astype(float)
    for _ in range(70):T/=T.sum(1,keepdims=True);T/=T.sum(0)
    H=walsh(T)
    results=[]
    for trans in (lambda x:x,lambda x:x^(x>>1),lambda x:(x^(x<<1))&(n-1)):
        W=np.array([.6**(-trans(i).bit_count()/2) for i in words]);
        results.append(tuple(round(np.linalg.norm((W[:,None]*op*W)[1:,1:],2),4) for op in (op,H)))
    return results,tuple(round(np.linalg.norm(o[1:,1:],2),4) for o in (op,H))

if __name__=='__main__':
    for L in (4,6,8):
        for a,b in [('0001','0010'),('01','001'),('001','010')]:print(L,a,b,experiment(L,digit(a,L),digit(b,L)),flush=True)
