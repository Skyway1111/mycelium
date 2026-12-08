import json,random,sys
import numpy as np
from flint import nmod_mat
from common import K,K1,G,linear,basis,instance,ainv

U=np.uint64
def look(rows):
    n=len(rows)
    return [np.array([linear(rows,v<<i) for v in range(256)],dtype=U) for i in range(0,n,8)]

class Model:
    def __init__(self,n,trial=0):
        self.n=n;self.mask=(1<<n)-1
        self.rows,self.d,self.t,self.seed,self.s=instance(n,trial)
        self.lut=look(self.rows)
    def mat(self,x):
        out=np.zeros_like(x)
        for j,t in enumerate(self.lut):
            out ^= t[(x>>(8*j))&255]
        return out
    def f(self,x):
        return ((x^(x>>self.s))*U(K))&U(self.mask)
    def fi(self,x):
        w=x*U(pow(K,-1,1<<self.n))&U(self.mask)
        return ainv(w,self.s,self.n)
    def syndrome(self,y):
        return self.f(y)^self.mat(self.f((y+U(self.d))&U(self.mask)))
    def invdiff(self,x):
        return (self.fi(x)-self.fi(self.mat(x)^U(self.t)))&U(self.mask)

def floor_sum(n,m,a,b):
    ans=0
    while True:
        qa,a=divmod(a,m);qb,b=divmod(b,m)
        ans+=qa*n*(n-1)//2+qb*n
        high=a*n+b
        if high<m:return ans
        n,b=divmod(high,m)
        m,a=a,m

def interval_xor(start,length,n,s):
    N=1<<n
    if start+length>N:
        return interval_xor(start,N-start,n,s)^interval_xor(0,length-(N-start),n,s)
    out=0
    while length:
        width=length.bit_length()-1
        if start:width=min(width,(start&-start).bit_length()-1)
        size=1<<width
        base=(start^(start>>s))&-size
        for j in range(n):
            out^=(floor_sum(size,1<<j,K,K*base)&1)<<j
        start+=size;length-=size
    return out

def anf(vals):
    coeff=vals.copy()
    k=(len(vals)-1).bit_length()
    for i in range(k):
        a=coeff.reshape(-1,2,1<<i)
        a[:,1]^=a[:,0]
    # Degree class ORs certify all vector-coordinate degrees.
    unions=[0]*(k+1)
    for lo in range(0,len(vals),1<<19):
        chunk=coeff[lo:lo+(1<<19)]
        weights=np.bitwise_count(np.arange(lo,lo+len(chunk),dtype=U))
        for d in range(k+1):
            unions[d]|=int(np.bitwise_or.reduce(chunk[weights==d],initial=0))
    return unions

def flatten(model,base,r,a,values,seed):
    rng=random.Random(seed)
    n=model.n;b=r-a
    nr,nc=1<<a,1<<b
    # Exhaust mixed-vector span through 24 bits; a full ambient rank is a stopping certificate.
    rows=list(range(nr)) if nr<=4096 else [0]+rng.sample(range(1,nr),511)
    cols=list(range(nc)) if nc<=4096 else [0]+rng.sample(range(1,nc),511)
    piv={}
    def block(rs,cs):
        y=U(base)+np.array(rs,dtype=U)[:,None]+(np.array(cs,dtype=U)[None,:]<<a)
        return model.syndrome(y) if values is None else values[y]
    for i in range(0,len(rows),32):
        rs=rows[i:i+32]
        mix=block(rs,cols)^block(rs,[0])^block([0],cols)^block([0],[0])
        piv=basis([*piv.values(),*map(int,mix.ravel())])
        if len(piv)==n:break
    # Computed full scalar matrix for n<=24. Larger domains use an explicitly sized minor.
    cap=4096 if n<=24 else 256
    rs=rows if len(rows)<=cap else [0]+rng.sample(rows[1:],cap-1)
    cs=cols if len(cols)<=cap else [0]+rng.sample(cols[1:],cap-1)
    truth=(block(rs,cs)&1).astype('uint8')
    sing=np.linalg.svd(truth.astype(float),compute_uv=False)
    tol=max(truth.shape)*np.finfo(float).eps*sing[0]
    numerical=int((sing>tol).sum())
    # Modular rank is an exact lower bound, and full rank certifies equality over R.
    modrank=int(nmod_mat(truth.tolist(),65521).rank())
    real_upper=min(len(np.unique(truth,axis=0)),len(np.unique(truth,axis=1)),*truth.shape)
    if modrank<real_upper and max(truth.shape)<=128:
        from flint import fmpz_mat
        real_upper=int(fmpz_mat(truth.tolist()).rank())
    return dict(free=r,base=hex(base),low_bits=a,whole_shape=[nr,nc],
            mixed_rank=len(piv),mixed_exact=(len(piv)==n or (len(rows)==nr and len(cols)==nc)),
            tested_scalar_shape=list(truth.shape),svd_rank=numerical,modular_rank=modrank,
            certified_real_upper_on_test=real_upper,least_singular=float(sing[-1]),
            largest_singular=float(sing[0]),svd_threshold=tol)

def run(n):
    model=Model(n);s=model.s;d=model.d;mask=model.mask
    vals=None
    if n<=24:
        vals=model.syndrome(np.arange(1<<n,dtype=U))
        unions=anf(vals)
        degrees=[max((j for j,v in enumerate(unions) if v>>i&1),default=-1) for i in range(n)]
        diffs=model.invdiff(np.arange(1<<n,dtype=U))
        du=anf(diffs)
        delta_degrees=[max((j for j,v in enumerate(du) if v>>i&1),default=-1) for i in range(n)]
    else:
        degrees=delta_degrees=None
    half=1<<(n-1)
    w0=interval_xor(0,half,n,s)
    w1=interval_xor(d,half,n,s)
    witness=w0^linear(model.rows,w1)
    if vals is not None:
        assert witness==int(np.bitwise_xor.reduce(vals[:half]))
    r=s if d%(1<<s)==0 else s-1
    base=model.seed&~((1<<s)-1)
    if r<s and d%(1<<s)>1<<r:base|=1<<r
    result=dict(n=n,shift=s,delta=hex(d),target=hex(model.t),rows=list(map(hex,model.rows)),
        syndrome_coordinate_degrees=degrees,inverse_difference_coordinate_degrees=delta_degrees,
        degree_upper=n-1,degree_n_minus_one_witness=hex(witness),full=flatten(model,0,n,n//2,vals,n),
        carry_fixed=flatten(model,base,r,r//2,vals,31+n))
    if r<=24:
        result['face_degree']=max(j for j,v in enumerate(anf(model.syndrome(U(base)+np.arange(1<<r,dtype=U)))) if v)
    return result
if __name__=='__main__':
    for arg in sys.argv[1:]:
        print(json.dumps(run(int(arg))),flush=True)

