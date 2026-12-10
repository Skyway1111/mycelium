"""Search for local Euclidean embeddings using all edges of the carry graph."""
from pathlib import Path
import sys

import numpy as np

W19 = Path(__file__).resolve().parent.parent / 'xsetseed_astra_w19_rectjoin'
sys.path.insert(0, str(W19))
from markers import rows


def coordinates(length, s, t):
    links = rows(length, s, t)
    edges = [(v, w) for v, mask in enumerate(links)
             for w in range(v, len(links)) if mask >> w & 1 and v != w]
    return np.array(edges).T


def initial(length):
    raw = np.arange(1 << length)
    index = np.arange(length)
    boundary = np.array([(int(v) & -int(v)).bit_length() - 1 if v else length - 1 for v in raw])
    gray = raw ^ (raw >> 1)
    return (1 - 2 * ((gray[:, None] >> index) & 1)) * (1.0 - .6 * (boundary[:, None] == index))


def signed_fit(L,s=0,t=0,steps=1100):
    """Optimize complementary feature vectors, retaining the diagonal edges."""
    v,w=coordinates(L,s,t)
    adj=rows(L,s,t)
    loops=np.array([i for i,a in enumerate(adj) if a>>i&1],dtype=int)
    v,w=np.r_[v,w,loops],np.r_[w,v,loops]
    n=1<<L;gray=initial(L)
    raw=1-2*((np.arange(n)[:,None]>>np.arange(L))&1)
    rng=np.random.default_rng(21021)
    extra=rng.normal(size=(n,L));extra-=extra.mean(axis=0)
    U=np.c_[gray,.25*raw,.06*extra]
    signs=np.r_[np.ones(L),-np.ones(2*L)]
    U/=np.linalg.norm(U,axis=1)[:,None]
    best=-1
    for k in range(steps):
        V=U*signs
        corr=(U[v]*V[w]).sum(axis=1)
        floor=corr.min()
        if floor>best:best,model=floor,U.copy()
        temp=.04*(.008**(k/steps));weights=np.exp(-(corr-floor)/temp)
        slope=np.stack([np.bincount(v,weights*V[w,j],n) for j in range(U.shape[1])],axis=1)
        slope-=(slope*U).sum(axis=1)[:,None]*U
        U+=min(.04,temp*1.4)/max(1e-16,np.linalg.norm(slope,axis=1).max())*slope
        U-=U.mean(axis=0);U/=np.linalg.norm(U,axis=1)[:,None]
    return best,model,signs
