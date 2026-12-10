"""Exact split character sums, with cyclic NTTs and physical-language certificates."""
import json
import math
import random
import sys
from time import perf_counter
from functools import cache
from pathlib import Path
import subprocess
import numpy as np
from language import *

I=np.int64
P1,P2=998244353,1004535809


@cache
def reverse(N):
    v=np.arange(N,dtype=I)
    rev=np.zeros(N,dtype=I)
    for _ in range(N.bit_length()-1):
        rev=2*rev+(v&1)
        v>>=1
    return rev


@cache
def roots(width,p,inverse):
    w=pow(3,(p-1)//width,p)
    if inverse:w=pow(w,-1,p)
    v=[1]
    for j in range(width//2-1):v.append(v[-1]*w%p)
    return np.array(v,dtype=I)


def ntt(A,p,inverse=False):
    for axis in range(A.ndim):
        X=np.moveaxis(A,axis,-1)
        N=X.shape[-1]
        X=np.ascontiguousarray(X[...,reverse(N)]%p)
        for e in range(1,N.bit_length()):
            width=1<<e
            V=X.reshape(-1,width)
            l=V[:,:width//2].copy()
            h=V[:,width//2:]*roots(width,p,inverse)%p
            V[:,:width//2]=(l+h)%p
            V[:,width//2:]=(l-h)%p
        if inverse:X=X*pow(N,-1,p)%p
        A=np.moveaxis(X,-1,axis)
    return A


def conv(A,F,bound):
    def one(p):return ntt(ntt(A,p)*ntt(F,p)%p,p,True)
    x=one(P1)
    mod=P1
    if 2*bound>=P1:
        y=one(P2)
        x=x+P1*(((y-x)*pow(P1,-1,P2))%P2)
        mod=P1*P2
    assert 2*bound<mod
    return np.where(x>mod//2,x-mod,x)


def bitsign(x,mask):
    return 1-2*(np.bitwise_count(np.asarray(x,dtype=np.uint64)&np.uint64(mask)).astype(I)&1)


def labels(layers,start_at,stop,st,l,h):
    states=np.array([st],dtype=np.int32)
    left=np.array([l],dtype=np.uint64)
    right=np.array([h],dtype=np.uint64)
    for i in range(start_at,stop):
        layer=np.array(layers[i],dtype=np.int32)
        next_st=[];next_l=[];next_h=[]
        for c in range(4):
            s=layer[states,c]
            valid=s>=0
            next_st.append(s[valid])
            next_l.append(left[valid]+np.uint64((c&1)<<i))
            next_h.append(right[valid]+np.uint64((c>>1)<<i))
        states,left,right=map(np.concatenate,(next_st,next_l,next_h))
    return states,left,right


def split2(layers,fixed,initial,l,h,alpha,beta):
    m=len(layers)
    cut=(m+fixed)//2
    M=1<<(m-cut)
    mask=(1<<m)-1
    st,left,right=labels(layers,fixed,cut,initial,l,h)
    xl=left*np.uint64(K2)&np.uint64(mask)
    xh=right*np.uint64(K2)&np.uint64(mask)
    phase=bitsign(xl,alpha% (1<<cut))*bitsign(xh,beta% (1<<cut))
    f=bitsign(np.arange(M),alpha>>cut)[:,None]*bitsign(np.arange(M),beta>>cut)[None,:]
    b=np.arange(M,dtype=I)
    bl,bh=np.broadcast_arrays(b[:,None],b[None,:])
    res=0
    for s in set(st.tolist()):
        current=np.full((M,M),s,np.int32)
        for i in range(cut,m):
            code=((bl>>(i-cut))&1)+2*((bh>>(i-cut))&1)
            current=np.where(current<0,-1,np.array(layers[i],dtype=np.int32)[current,code])
        yes=(current>=0).astype(I)
        ix=(-pow(K2,-1,M)*b)%M
        C=conv(yes[np.ix_(ix,ix)],f,M*M)
        v=st==s
        res+=int(np.dot(phase[v],C[xl[v]>>cut,xh[v]>>cut]))
    return res,len(st),M*M,len(set(st.tolist()))


def marginal(layers,cut,alpha):
    # Integrate the unobserved right label exactly, keeping path multiplicities.
    m=len(layers)
    X=np.ones((1,1),dtype=I)
    for i in range(cut):
        to=np.array(layers[i])
        Y=np.zeros((to.max()+1,2*X.shape[1]),dtype=I)
        w=X.shape[1]
        for s,row in enumerate(to):
            for c,t in enumerate(row):
                if t>=0:Y[t,(c&1)*w:((c&1)+1)*w]+=X[s]
        X=Y
    last=np.array(layers[-1])
    Z=np.ones((last.max()+1,1),dtype=I)
    for i in reversed(range(cut,m)):
        Y=np.zeros((len(layers[i]),2*Z.shape[1]),dtype=I)
        for s,row in enumerate(layers[i]):
            for c,t in enumerate(row):
                if t>=0:Y[s,c&1::2]+=Z[t]
        Z=Y
    M=1<<(m-cut)
    b=np.arange(M,dtype=I)
    ix=(-pow(K2,-1,M)*b)%M
    xl=np.arange(1<<cut,dtype=np.uint64)*np.uint64(K2)&np.uint64((1<<m)-1)
    sign=bitsign(xl,alpha% (1<<cut))
    f=bitsign(b,alpha>>cut)
    total=0
    for s in range(len(Z)):
        c=conv(Z[s,ix],f,int(Z[s].sum()))
        total+=int(np.dot(X[s]*sign,c[xl>>cut]))
    return total


def child(mode,payload):
    return json.loads(subprocess.check_output(['./transfer',mode],input=' '.join(str(x) for x in payload),text=True))


def run(n):
    m=n//2
    fixed=20 if n==64 else 0
    L=automaton(n,n<64)
    st,l,h=start(n,L,fixed)
    rng=random.Random(79413+n)
    rr=independent(rng,2*m,min(n,16))
    rows=[(x% (1<<m),x>>m) for x in rr]
    alpha=rng.getrandbits(m)|(1<<(m-1))
    beta=rng.getrandbits(m)|(1<<(m-1))
    t=perf_counter()
    val,npref,ngrid,states=split2(L,fixed,st,l,h,alpha,beta)
    splitTime=perf_counter()-t
    t=perf_counter()
    _,left,right=labels(L,fixed,m,st,l,h)
    xl=left*np.uint64(K2)&np.uint64((1<<m)-1)
    xh=right*np.uint64(K2)&np.uint64((1<<m)-1)
    value=int(np.dot(bitsign(xl,alpha),bitsign(xh,beta)))
    directTime=perf_counter()-t
    assert value==val and len(left)==count(L[fixed:],st)
    unscaled=None
    if n<64:
        _,d,_=inputs(n)
        s=(27*n+32)//64
        y=np.arange(1<<(m+s),dtype=np.uint64)
        yh=y+np.uint64(d)
        low=np.uint64((1<<m)-1)
        actual=np.unique(((y^(y>>s))&low)|(((yh^(yh>>s))&low)<<m))
        assert np.array_equal(actual,np.sort(left|(right<<m)))
        unscaled=int(np.dot(bitsign(xl,alpha),np.ones(len(xl),dtype=I)))
    t=perf_counter()
    marg=marginal(L,m//2,alpha)
    mtime=perf_counter()-t
    if n<64:assert marg==unscaled
    data=dict(n=n,scope='slice' if n==64 else 'union',fixed=fixed,delta=hex(inputs(n)[1]),
              alpha=hex(alpha),beta=hex(beta),language_widths=[len(z) for z in L],
              size=len(xl),unsliced_size=count(L),mixed_character=val,prefixes=npref,suffix_grid=ngrid,
              interface_states=states,split_seconds=splitTime,direct_seconds=directTime,
              marginal_full=marg,marginal_seconds=mtime,projected=[])
    syn=np.zeros(len(xl),dtype=np.int32)
    for i,(a,b) in enumerate(rows):
        syn|=(((bitsign(xl,a)*bitsign(xh,b))<0).astype(np.int32))<<i
    for r in [4,8,12,16]:
        if r>len(rr):continue
        payload=[m,fixed,st,l,h,r]+[v for row in rows[:r] for v in row]
        for layer in L[fixed:]:
            payload.extend([len(layer),*(x for row in layer for x in row)])
        out=child('carry',payload)
        ct=np.bincount(syn% (1<<r),minlength=1<<r)
        assert out['size']==len(xl) and out['target0']==ct[0] and out['empty']==int((ct==0).sum())
        target=int(np.flatnonzero(ct==0)[0]) if np.any(ct==0) else 0
        filtered=child('filtered',[*payload[:6],target,*payload[6:]])
        assert filtered['size']==ct[target]
        out['filtered']=dict(target=target,accepted=filtered['size'],tests=filtered['tests'],edges=filtered['edges'],
                             peak=max(filtered['states']),seconds=filtered['seconds'])
        out['modular_false_zero_bins']={str(p):int(np.count_nonzero((ct>0)&(ct%p==0))) for p in (3,17,257)}
        data['projected'].append(dict(r=r,**out))
    data['seeds']=[]
    B,_,_=inputs(n)
    row_rng=random.Random(21491+n)
    A=independent(row_rng,n,n)
    # Dense independent observation halves. B above is invertible by construction.
    obs=list(zip(A,B))
    free=24 if n==64 else n
    anchor=(0x3a948f45d81caa31 & ~((1<<free)-1)) if n==64 else 0
    for r in [4,8,12,16]:
        if r>n:continue
        data['seeds'].append(dict(r=r,base=hex(anchor),free=free,**child('seed',[n,free,anchor,r,*[v for row in obs[:r] for v in row]])))
    return data


if __name__=='__main__':
    for arg in sys.argv[1:]:
        n=int(arg)
        out=run(n)
        Path(f'contraction{n}.json').write_text(json.dumps(out,indent=1)+'\n')
        print(n,out['size'],out['mixed_character'],flush=True)
