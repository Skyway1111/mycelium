"""Walsh certificates for positive-product memberships, with arbitrary cancellations."""
from fractions import Fraction as F
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'xsetseed_astra_w10_frontier'))
from sparse_four import carry,walsh

SCALE=65536


def row_bound(r,z,M):
    ok,_=carry(r)
    t=walsh(z.astype(np.int64))
    v=np.sort(np.maximum(-t[~ok],0))[::-1]
    q,tail=divmod(M,3)
    return int(t[ok].sum())-3*int(np.maximum(-t[ok],0).sum())-3*int(v[:q].sum())-tail*int(v[q])


def search(r,M,steps,initial=None):
    ok,f=carry(r);n=len(ok)
    x=ok.astype(float);old=x.copy();y=np.zeros(n) if initial is None else initial/SCALE
    best=0;zz=np.zeros(n,dtype=np.int64)
    for it in range(steps):
        y=np.clip(y+.85*walsh(2*x-old)/np.sqrt(n),-1,1)
        old=x.copy()
        raw=x-.85*walsh(y)/np.sqrt(n)
        x[ok]=np.clip(raw[ok],1,4)
        v=raw[~ok];lo=0.;hi=max(0.,v.max())
        for _ in range(18):
            mid=(lo+hi)/2
            if np.clip(v-mid,0,3).sum()>M:lo=mid
            else:hi=mid
        x[~ok]=np.clip(v-hi,0,3)
        if it%20==19:
            trial=np.rint(y*SCALE).astype(np.int64)
            lb=row_bound(r,trial,M)
            if lb>best:best,zz=lb,trial
    return zz,best/(n*SCALE),np.abs(walsh(x)).sum()/n


def threshold(r,z):
    ok,_=carry(r)
    assert z.shape==(len(ok),) and np.abs(z).max()<=SCALE
    h=walsh(z.astype(np.int64))
    gap=int(h[ok].sum())-3*int(np.maximum(-h[ok],0).sum())-4*len(ok)*int(np.abs(z).max())
    assert gap>0
    loss=0
    for i,c in enumerate(np.sort(np.maximum(-h[~ok],0))[::-1]):
        if loss+3*int(c)>=gap:return 3*i+F(gap-loss,int(c))
        loss+=3*int(c)
    raise AssertionError('insufficient adverse mass')


def generate():
    out={}
    for r,m in ((10,26),(11,82),(12,225),(13,540),(14,1200),(15,2640)):
        z,_,_=search(r,m,1100)
        z2,_,_=search(r,int(threshold(r,z))+1,1400,initial=z)
        out['pos'+str(r)]=max((z,z2),key=lambda a:threshold(r,a)).astype(np.int32)
    return out


if __name__=='__main__':
    from width9 import verify
    verify()
    with np.load(Path(__file__).with_name('signed_witness.npz')) as data:
        totals=(13359,87333,459855,2196812,9940469,43439238)
        for r,expected in enumerate(totals,10):
            v=threshold(r,data['pos'+str(r)])
            total=-(-v.numerator*(1<<(r-1))//v.denominator)
            assert total==expected
            print('width, mean memberships, total at least:',r,v,total)
        pairs=v-2*123-F(39,4)
        assert pairs==F(487019517,203300)
        print('two-term zeros per row at width 15:',pairs)
