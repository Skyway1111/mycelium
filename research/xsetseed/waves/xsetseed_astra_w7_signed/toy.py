"""Exhaustively check carry multiplicities, Walsh eigenvalues and midpoint factors."""
import json
from pathlib import Path
import numpy as np


def walsh(f):
    a = f.copy()
    h = 1
    while h < len(a):
        for i in range(0,len(a),2*h):
            x, y = a[i:i+h].copy(), a[i+h:i+2*h].copy()
            a[i:i+h], a[i+h:i+2*h] = x+y, x-y
        h *= 2
    return a


def check(r):
    N = 1<<r
    idx = np.arange(N)
    h = sum(1<<i for i in range(0,r,2))
    f = np.bincount(idx ^ ((idx+h)%N), minlength=N)
    for d, freq in enumerate(f):
        zeros = (N-1)^d
        ok = (d & 1) and not (zeros & (zeros>>1))
        assert freq == (2**(1+(zeros & (N//2-1)).bit_count()) if ok else 0)
    eig = walsh(f)
    mid = r//2
    nl, nh = 1<<mid, N>>mid
    lo = np.zeros((nl,2),dtype=int)
    hi = np.zeros((nh,2),dtype=int)
    for v in range(nl):
        w = v+h%nl
        lo[v^(w%nl), w//nl] += 1
    for v in range(nh):
        for c in range(2):
            hi[v^((v+h//nl+c)%nh),c] += 1
    # Feature indexed by the short low bits, the long high bits, and carry.
    U = np.zeros((N,nl,nh,2),dtype=np.int16)
    V = np.zeros_like(U)
    for x in range(N):
        U[x,:,x//nl,:] = lo[(x%nl)^np.arange(nl)]
        V[x,x%nl,:,:] = hi[(x//nl)^np.arange(nh)]
    U,V = U.reshape(N,-1), V.reshape(N,-1)
    assert np.array_equal(U@V.T, f[idx[:,None]^idx])
    support = (f[idx[:,None]^idx]>0).astype(np.int16)
    assert np.array_equal(support.any(0), np.ones(N,dtype=bool))
    assert np.count_nonzero(support)*8 > N*N
    assert np.all((support>0) <= (((idx[:,None]^idx)&1)==1))
    steps = [d^(N-1) for d in np.flatnonzero(f)]
    assert all((1<<i) in steps for i in range(1,r))
    for odd in range(1,N,2):
        other = np.bincount(idx ^ ((idx+odd)%N),minlength=N)
        assert np.flatnonzero(walsh(other)==0).tolist() == [2,3]
    z = walsh((f>0).astype(int))
    assert np.count_nonzero(eig) == N-2
    return dict(r=r, masks=int(np.count_nonzero(f)), edges=int(N*np.count_nonzero(f)),
                rank=int(np.count_nonzero(eig)), support_rank=int(np.count_nonzero(z)),
                nuclear=int(np.sum(abs(eig))), gamma2_num=int(np.sum(abs(eig))),
                gamma2_den=N, support_gamma2_num=int(sum(abs(z))),
                midpoint_U=int(np.count_nonzero(U,1).max()),
                midpoint_V=int(np.count_nonzero(V,1).max()),
                eigenvalues=eig.tolist())


if __name__ == '__main__':
    out = [check(r) for r in range(2,9)]
    Path('data').mkdir(exist_ok=True)
    Path('data/toy.json').write_text(json.dumps(out,indent=2)+'\n')
    for row in out:
        print(*(row[k] for k in ('r','masks','edges','rank','support_rank','nuclear',
                                 'midpoint_U','midpoint_V')))
