from spectra import *
def experiment(n):
    m,words=stern_model() if n==64 else (Model(n),[])
    V=next(adapted(m))[1];W=complement(n,V,random.Random(193+n));W=W[:12] if n==64 else W
    X=mat(tables(V),np.arange(1<<len(V),dtype=np.uint64));Y=mat(tables(W),np.arange(1<<len(W),dtype=np.uint64))
    a,b=len(X),len(Y);start=time.perf_counter()
    T=syndrome(m,X[:,None]^Y[None,:],'xH')
    prep=time.perf_counter()-start
    best=None;start=time.perf_counter()
    alphas=[min(words,key=int.bit_count)&m.m] if n==64 else range(1,1<<n)
    if a<=8:
        row=1-2*((np.arange(1<<(a-1))[:,None]>>np.arange(a))&1).astype(np.int32)
    else:row=1-2*np.random.default_rng(1411).integers(0,2,size=(1,a),dtype=np.int32)
    for alpha in alphas:
        sign=1-2*(np.bitwise_count(T&alpha)&1).astype(np.int32)
        vals=row@sign
        ii=int(np.argmax(np.abs(vals).sum(axis=1)));s=int(np.abs(vals[ii]).sum())
        if best is None or s>best['score']:
            pred=row[ii,:,None]*np.where(vals[ii]>=0,1,-1)[None,:]
            misses=T[pred!=sign]
            best=dict(alpha=alpha,score=s,exceptions=len(misses),affected_targets=len(np.unique(misses)),
                sigma=float(np.linalg.svd(sign.astype(float),compute_uv=False)[0]) if n==64 else None,
                example_missed_target=int(misses.flat[0]) if len(misses) else None)
    return dict(n=n,nrows=a,ncols=b,row_basis=V,col_basis=W,all_sign_rows=a<=8,all_masks=n==12,table_sec=prep,
            profile_sec=time.perf_counter()-start,**best)
if __name__=='__main__':dump('thin.jsonl',[experiment(12),experiment(64)])
