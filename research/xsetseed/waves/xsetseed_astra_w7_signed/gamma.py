"""Numerical primal/dual estimates for gamma_2. Exact elementary bounds are in verify.py."""
import json
import subprocess
import sys
from pathlib import Path
import numpy as np


def factors(A,p,q):
    root = np.sqrt(q)
    gram = ((A.T*p) @ A)*root[:,None]*root[None,:]
    eig, basis = np.linalg.eigh(gram)
    val = np.sqrt(np.maximum(eig,0))
    safe = np.maximum(val,max(val.max()*1e-8,1e-10))
    R = ((basis/safe) @ basis.T)*root[:,None]*root[None,:]
    v = ((basis*basis) @ safe)/q
    return R,v,val.sum()


def fit(rows):
    B,C = rows.shape
    keep = np.unique(np.r_[np.linspace(0,B-1,256,dtype=int), rows.argmax(axis=0)])
    best_upper, best_lower = float('inf'), 0
    for iter_block in range(6):
        A = rows[keep].astype(float)
        p = np.full(len(A),1/len(A))
        q = np.full(C,1/C)
        for it in range(400):
            R,v,lower = factors(A,p,q)
            u = np.sum((A@R)*A,axis=1)
            if it>4 and max(u)*max(v) < (1.001*lower)**2:
                break
            p *= np.maximum(0,u); p /= p.sum()
            q *= np.maximum(0,v); q /= q.sum()
            p = (1-1e-6)*p + 1e-6/len(p)
            q = (1-1e-6)*q + 1e-6/len(q)
        upper2 = 0
        new = []
        for j in range(0,B,8192):
            W = np.asarray(rows[j:j+8192],dtype=float)
            norms = ((W@R)*W).sum(1)
            worst = np.argpartition(norms,-min(8,len(norms)))[-8:]
            upper2 = max(upper2, norms[worst].max())
            new.extend(j+worst[norms[worst]>1.001*max(u)])
        best_upper=min(best_upper,(max(v)*upper2)**0.5)
        best_lower=max(best_lower,lower)
        if not new or best_upper<1.002*best_lower:
            break
        keep = np.union1d(keep,np.array(new,dtype=int))
    return [float(best_lower),float(best_upper)]


if __name__ == '__main__':
    for n in map(int,sys.argv[1:]):
        B,C = map(int,subprocess.check_output(['./census',str(n)]).split())
        results={}
        for name in ('seed','raw','cover'):
            rows = np.memmap(name+'.bin',dtype=np.uint16,mode='r',shape=(B,C))
            results[name]=fit(rows)
            print(n,name,results[name],flush=True)
            Path(name+'.bin').unlink()
        for name in ('pre','short_keys'):
            Path(name+'.bin').unlink()
        Path(f'data/gamma_{n}.json').write_text(json.dumps(results,indent=2)+'\n')
