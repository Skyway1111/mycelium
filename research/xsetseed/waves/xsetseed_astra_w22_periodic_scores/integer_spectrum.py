"""Spectral-radius proof by exact dyadic squaring and row-sum bounds."""
from math import gcd
import numpy as np


def square(X):
    # Binary64 BLAS is an exact integer dot product under this partial-sum bound.
    # A row of abs(X) times its largest entry bounds every dot product absolutely.
    bound=int(np.abs(X).sum(1).max())*int(np.abs(X).max())
    if bound < 1<<52:
        y=X.astype(np.float64)
        return (y@y.T).astype(np.int64)
    if bound >= 1<<62:
        raise OverflowError('dyadic square outside int64')
    lo=X%4096;hi=X//4096
    a=hi.astype(np.float64);b=lo.astype(np.float64)
    for x in (hi,lo):
        assert int(np.abs(x).sum(1).max())*max(int(np.abs(hi).max()),4095)<1<<52
    aa=(a@a.T).astype(np.int64);bb=(b@b.T).astype(np.int64);ab=(a@b.T).astype(np.int64)
    return (aa<<24)+((ab+ab.T)<<12)+bb


def certifies(U,cap,scale=1<<25):
    n=len(U);degree=int(U[0].sum());assert 0<cap<=100000
    den=n*degree*cap;num=100000*scale;k=gcd(den,num);den//=k;num//=k
    assert n*degree*num+den<1<<63
    X=((n*U-degree)*num+den//2)//den
    # If the true symmetric normalized operator has norm >= 1, the current
    # dyadic matrix has norm >= (scale-deficit)/scale at every step.
    deficit=n
    for j in range(9):
        if int(np.abs(X).sum(1).max()) < scale-deficit:return j
        # A large failed proposal should stop before its entries overflow.
        if int(np.abs(X).max())>2*scale:return None
        X=(square(X)+scale//2)//scale
        deficit=2*deficit+n
    return None
