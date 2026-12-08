"""Exact bounds for the translation-averaged four-name Walsh relaxation."""
from itertools import product
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'xsetseed_astra_w10_frontier'))
from sparse_four import carry,walsh

SCALE=65536


def patterns():
    groups=[set(),set()]
    for size in range(5):
        for signs in product([-1,1],repeat=size):
            for labels in product(range(size),repeat=size):
                classes=sorted(set(labels))
                excess=[sum(a for a,b in zip(signs,labels) if b==v) for v in classes]
                suffix=[sum(excess[i:]) for i in range(len(excess))]
                K=sum(d*(d+1)//2 for d in excess)
                if max(suffix,default=0)>0:
                    groups[1].add((K,0,0,int(size==4),0,int(size==3 and K==6),int(size==4 and K==10)))
                if not any(suffix) or min(suffix)<0<max(suffix):
                    three=int(size==3)
                    four=int(size==4)
                    groups[0].add((K,three,three*(K-1),four,four,0,0))
    return [np.array(sorted(s),dtype=np.int64) for s in groups]


def lower(r,leaks,pd,steps=220):
    from scipy.optimize import minimize
    ok,f=carry(r)
    n=len(ok)
    rt=np.sqrt(n)
    # The four-shared zero cap follows from one possible four-circuit per support.
    limits=np.array([leaks,pd,5,3.25,76,1])
    G=list(zip((np.flatnonzero(~ok),np.flatnonzero(ok)),patterns()))
    def objective(x,tau):
        z,l=x[:n],x[n:]
        h=walsh(z)/rt
        grad=np.empty(n)
        dl=-limits.copy()
        val=-float(l@limits)
        for ix,P in G:
            v=P[:,0,None]*h[ix]+(P[:,1:]@l)[:,None]
            m=v.min(axis=0)
            a=np.exp((m-v)/tau)
            w=a.sum(axis=0)
            probs=a/w
            grad[ix]=P[:,0]@probs
            dl+=P[:,1:].T@probs.sum(axis=1)
            val+=(m-tau*np.log(w)).sum()
        return -val/rt,-np.r_[walsh(grad)/rt,dl]/rt
    z=np.r_[np.clip(f/10,-1,1),np.full(len(limits),.5)]
    best=-10**18
    for tau in (.07,.018,.005,.0015,.0004):
        res=minimize(objective,z,args=(tau,),jac=True,method='L-BFGS-B',
                     bounds=[(-1,1)]*n+[(0,None)]*len(limits),
                     options={'maxiter':steps,'ftol':1e-13,'maxcor':10})
        z=res.x
        zz=np.rint(SCALE*z[:n]).astype(np.int64)
        l=np.rint(rt*SCALE*z[n:]).astype(np.int64)
        assert np.abs(zz).max()<=SCALE and l.min()>=0
        h=walsh(zz)
        val=-int(l@np.rint(4*limits).astype(np.int64))
        for ix,P in G:
            val+=4*int((P[:,0,None]*h[ix]+(P[:,1:]@l)[:,None]).min(axis=0).sum())
        if val>best:
            best=val
            witness=(zz,l)
    return witness


def upper(r,m,steps=400):
    ok,_=carry(r)
    n=len(ok)
    z=ok.astype(float)
    old=z.copy()
    dual=np.zeros(n)
    for _ in range(steps):
        dual=np.clip(dual+.85*walsh(2*z-old)/np.sqrt(n),-1,1)
        old=z.copy()
        v=(z-.85*walsh(dual)/np.sqrt(n))[~ok]
        lo,hi=0.,max(0.,v.max())
        for _ in range(22):
            mid=(lo+hi)/2
            if np.clip(v-mid,0,3).sum()>3*m:lo=mid
            else:hi=mid
        z[~ok]=np.clip(v-hi,0,3)
    values=np.floor(z*SCALE).astype(np.int64)
    assert np.all(values[ok]==SCALE) and values.min()>=0 and values.max()<=3*SCALE
    mass=int(values[~ok].sum())
    assert mass<=3*m*SCALE
    witness=np.rint(dual*SCALE).astype(np.int64)
    assert np.abs(witness).max()<=SCALE
    h=walsh(witness)
    bad=np.maximum(-h[~ok],0)
    cert=int(h[ok].sum())-3*int(np.partition(bad,len(bad)-m)[-m:].sum()) if m else int(h[ok].sum())
    return values,witness


def audit(data,r,pd):
    ok,_=carry(r)
    n=len(ok)
    z,l=data['z'+str(r)+'_'+str(pd)],data['l'+str(r)+'_'+str(pd)]
    assert z.shape==(n,) and l.shape==(6,) and np.abs(z).max()<=SCALE and l.min()>=0
    limits=np.array([4*(123 if r==15 else 124),4*pd,20,13,304,4])
    h=walsh(z.astype(np.int64))
    value=-int(l@limits)
    for ix,P in zip((np.flatnonzero(~ok),np.flatnonzero(ok)),patterns()):
        value+=4*int((P[:,0,None]*h[ix]+(P[:,1:]@l)[:,None]).min(axis=0).sum())
    return value,4*n*SCALE


def check_unit(data,r,m):
    ok,_=carry(r)
    n=len(ok)
    z,x=data['dual'+str(r)],data['fake'+str(r)]
    assert x.shape==z.shape==(n,) and np.max(np.abs(z))<=SCALE
    assert np.all(x[ok]==SCALE) and x.min()>=0 and x.max()<=3*SCALE
    assert int(x[~ok].sum())<=3*m*SCALE
    primal=int(np.abs(walsh(x.astype(np.int64))).sum())
    h=walsh(z.astype(np.int64))
    bad=np.maximum(-h[~ok],0)
    dual=int(h[ok].sum())-3*int(np.partition(bad,len(bad)-(m-1))[-(m-1):].sum())
    unit=n*SCALE
    assert dual>10*unit>primal
    print('unit/three proxy width, integer budget, dual below budget, upper at budget, unit:',r,m,dual,primal,unit)


def build():
    out={}
    for r,pd in [(15,159),(15,158),(15,246),(14,248)]:
        z,l=lower(r,123 if r==15 else 124,pd,1500)
        out['z'+str(r)+'_'+str(pd)]=z.astype(np.int32)
        out['l'+str(r)+'_'+str(pd)]=l
        print('generated numerical dual',r,pd,audit(out,r,pd),flush=True)
    for r,m in [(14,18),(15,101)]:
        out['fake'+str(r)]=upper(r,m,1600)[0].astype(np.int32)
        out['dual'+str(r)]=upper(r,m-1,1600)[1].astype(np.int32)
    from memberships import generate
    out.update(generate())
    np.savez_compressed(Path(__file__).with_name('signed_witness.npz'),**out)


if __name__=='__main__':
    if '--build' in sys.argv:build()
    with np.load(Path(__file__).with_name('signed_witness.npz')) as data:
        for r,p in [(15,159),(15,158),(15,246),(14,248)]:
            a,b=audit(data,r,p)
            print('all patterns',r,p,a,b,a/b)
            if r==15 and p in (158,159):assert a>10*b
            if (r,p)==(15,246):assert 100000*a>942897*b
            if (r,p)==(14,248):assert 1000*a>6756*b
        for r,m in [(14,18),(15,101)]:check_unit(data,r,m)
        for r in range(9,14):
            ok,f=carry(r)
            assert int(np.abs(f).sum())<10*len(ok)
