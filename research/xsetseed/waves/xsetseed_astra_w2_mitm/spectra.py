from common import *
import sys,time,itertools
def syndrome(m,z,where):
    n=m.n
    if where=='xH':
        w=z*pow(K2,-1,1<<n)&m.m
        y=unshift(w,m.b,n)
        u=(unshift(y*pow(K1,-1,1<<n)&m.m,m.a,n)-G)&m.m
    elif where=='w':
        y=unshift(z,m.b,n);u=unshift(y*pow(K1,-1,1<<n)&m.m,m.a,n)
    elif where=='y':u=unshift(z*pow(K1,-1,1<<n)&m.m,m.a,n)
    else:u=z
    return m.mix(u)^mat(m.bt,m.mix((u+G)&m.m))
def globaldc(n):
    m=Model(n); N=1<<n;counts=np.zeros(N,np.int32)
    for lo in range(0,N,1<<17):
        z=np.arange(lo,min(N,lo+(1<<17)),dtype=np.uint64)
        np.add.at(counts,syndrome(m,z,'u'),1)
    wc=fwht(counts)
    j=int(np.argmax(np.abs(wc[1:])))+1
    return dict(n=n,mask=j,signed_sum=int(wc[j]),peak=abs(int(wc[j]))/N,occupied=int(np.count_nonzero(counts)))
def stern_model():
    m=Model(64);rng=random.Random(4938971+6400)
    def half():
        while True:
            r=[rng.getrandbits(64) for i in range(64)]
            if len(span(r))==64:return r
    L,H=half(),half(); lc,hc=columns_to_rows(L,64),columns_to_rows(H,64)
    m.cols=[solve(lc,c) for c in hc];m.bt=tables(m.cols)
    words=json.loads((ROOT.parent/'xsetseed_astra_comb2'/'stern64.json').read_text())[0]['words']
    for w in words:assert sum(parity((w&m.m)&c)<<i for i,c in enumerate(m.cols))==w>>64
    return m,words
def aligned(m):
    # Search the kernel of all upper output bits and optimize the signed Fourier
    # prediction of the carry-free multiplier parity at the retained low taps.
    # The cost is measured by exact marginal parity correlations over low K2 inputs.
    n=m.n;k=n//2+min(4,n//4)
    cons=[((1<<i)>>k)|((sum(((c>>i)&1)<<j for j,c in enumerate(m.cols))>>k)<<(n-k)) for i in range(n)]
    basis=kernel(cons);btcols=columns_to_rows(m.cols,n)
    rows=[]
    for v in range(1,1<<min(12,len(basis))):
        alpha=apply(basis,v);beta=apply(btcols,alpha)
        rows.append(((max(alpha.bit_length(),beta.bit_length()),alpha.bit_count()+beta.bit_count()),alpha,beta))
    # Exact on the tested integer sample, with input mask chosen from the three
    # sparse low-tap linearizations of K2. Full spectra are reported separately.
    x=np.random.default_rng(8217+n).bit_generator.random_raw(1<<13)&m.m
    y=x*K2&m.m; out=[]
    for _,a,b in sorted(rows)[:48]:
        def score(mask):
            taps=[mask, mask^(mask>>1), mask^(mask>>1)^(mask>>3)]
            return max(abs(8192-2*int(np.count_nonzero((np.bitwise_count((y&mask)^(x&q))&1)))) for q in taps)
        out.append((score(a)*score(b),a,b))
    return max(out) if out else (0,1,apply(btcols,1))
def table(m,where,side):
    n=m.n
    V=next(adapted(m))[1]
    rng=random.Random(300+n);C=complement(n,V,rng)
    if len(V)>side: A=V[:side];B=C[:side]
    else:A=V+C[:side-len(V)]; B=C[side-len(V):2*side-len(V)]
    assert len(A)==len(B)==side and len(span(A+B))==2*side
    ids=np.arange(1<<side,dtype=np.uint64)
    z=mat(tables(A),ids)[:,None]^mat(tables(B),ids)[None,:]
    base=0 if n==2*side else rng.getrandbits(n)
    return syndrome(m,z^base,where),A,B,base
def spectrum(n,where,full=False):
    m,words=stern_model() if n==64 else (Model(n),[])
    side=min(n//2,7) if n!=20 else 8
    if n==12:side=6
    T,A,B,base=table(m,where,side); length=T.size; dim=1<<side
    _,ca,cb=aligned(m)
    if full:alphas=range(1,1<<n)
    elif words:alphas=list(dict.fromkeys([ca]+[w&m.m for w in words]))
    else:alphas=list(dict.fromkeys([ca,1,3,7,17,m.m]))
    data=[];spect=[];best=(0,0);maxsv=(0,0)
    for alpha in alphas:
        sign=(1-2*(np.bitwise_count(T&alpha)&1).astype(np.int32))
        spec=np.linalg.svd(sign.astype(float),compute_uv=False)
        w=fwht(fwht(sign).T.copy()).T
        ix,iy=np.unravel_index(np.argmax(np.abs(w)),w.shape)
        # For linear input differences, autocorrelation is the inverse WHT of W^2.
        ac=fwht(fwht(w.astype(np.int64)**2).T.copy()).T//length
        # Cross-list differential: require nonzero deltas on both private sides.
        di,dj=np.unravel_index(np.argmax(np.abs(ac[1:,1:])),(dim-1,dim-1))
        di+=1;dj+=1
        v=abs(int(w[ix,iy]))
        if v>best[0]:best=v,alpha
        if spec[0]>maxsv[0]:maxsv=float(spec[0]),alpha
        data.append([alpha,int(sign.sum()),int(ix),int(iy),int(w[ix,iy]),float(spec[0]),int(di),int(dj),int(ac[di,dj])])
        spect.append(spec)
    tag=f'{n}_{where}'
    np.savez_compressed(ROOT/f'spectrum_{tag}.npz',map=T,all_singular_values=np.array(spect))
    cert={}
    if n==12:
        sys.path.append(str(ROOT.parent/"xsetseed_astra_way1"/"mathdeps"))
        from flint import fmpz_mat
        for a in {best[1],maxsv[1]}:
            sign=1-2*(np.bitwise_count(T&a)&1).astype(np.int64)
            gram=sign@sign.T
            cert[str(a)]=list(map(str,fmpz_mat(gram.tolist()).charpoly().coeffs()))
    return dict(n=n,where=where,row_basis=A,col_basis=B,base=base,side=side,masks=len(data),walsh_peak=best,
            sigma_peak=maxsv,carry_aligned=[ca,cb],data=data,gram_polynomials=cert)
if __name__=='__main__':
    if sys.argv[1]=='dc':
        rows=[]
        for n in map(int,sys.argv[2:]):
            rows.append(globaldc(n));dump('walsh_dc.jsonl',rows)
    else:
        for n in map(int,sys.argv[2:]):
            for where in (['u','y','w','xH'] if n in (12,64) else ['y']):
                t=time.perf_counter();row=spectrum(n,where,n==12);dump(f'spectral_{n}_{where}.jsonl',[row]);print(n,where,round(time.perf_counter()-t,2),flush=True)
