"""Exact small-width distributions and conditional quartet counts; full-width sample."""
import argparse, json, math
import numpy as np
from model import G, K1, K2, parameters, dense

def summaries(counts):
    nonzero=counts[counts!=0]
    f,k=np.unique(nonzero,return_counts=True)
    total=int(np.dot(f.astype('uint64'),k.astype('uint64')))
    p=f.astype(float)/total
    return dict(support=int(len(nonzero)),max_frequency=int(f[-1]),entropy=float(-np.dot(k*p,np.log2(p))),
                ordered_distinct_collisions=int(np.dot(k.astype('uint64'),f.astype('uint64')*(f-1).astype('uint64'))))

def run(n, bits):
    mask,a,b=parameters(n)
    if n==64:
        u=np.random.Generator(np.random.PCG64(123791)).integers(0,1<<64,1<<bits,dtype='uint64')
    else: u=np.arange(1<<n,dtype='uint64')
    yl,yh=[(v^(v>>a))*K1&mask for v in (u,(u+G)&mask)]
    wl,wh=[y^(y>>b) for y in (yl,yh)]
    xl,xh=(wl*K2)&mask,(wh*K2)&mask
    vals={'dy':(yh-yl)&mask,'xy':yl^yh,'dw':(wh-wl)&mask,'xx':xl^xh}
    del yl,yh,wl,wh
    res={'n':n,'sample':len(u),'fields':{},'joins':{}}
    raw={}
    for name,v in vals.items():
        counts=(np.unique(v,return_counts=True)[1] if n==64 else np.bincount(v.astype('int64'),minlength=1<<n).astype('uint32'))
        res['fields'][name]=summaries(counts)
        if n<64 and name in ('dy','xy'): raw[name]=counts
    if n<64:
        np.savez_compressed(f'distribution{n}.npz',**raw)
        rows,seed=dense(n,0); syn=np.zeros_like(xl)
        for i,r in enumerate(rows):
            parity=np.bitwise_count((xl&(r&mask))^(xh&(r>>n)))&1
            syn|=parity.astype('uint64')<<i
        res['answers']=np.flatnonzero(syn==syn[seed]).tolist()
        for name,v in [('dw',vals['dw']),('xx',vals['xx']),('syndrome',syn)]:
            z=(vals['dy']<<n)|v
            counts=np.unique(z,return_counts=True)[1]
            res['joins'][name]=summaries(counts)
        # When only low bits of the final modular difference are known, an oracle tests membership.
        res['dw_low_support']=[int(np.count_nonzero(np.bincount((vals['dw']&((1<<p)-1)).astype('int64')))) for p in range(max(1,n-5),n+1)]
    return res

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('n',type=int);p.add_argument('--bits',type=int,default=24)
    a=p.parse_args();print(json.dumps(run(a.n,a.bits),indent=1))
