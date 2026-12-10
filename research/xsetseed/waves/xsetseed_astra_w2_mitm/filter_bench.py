from spectra import *
def run():
    z=json.loads((ROOT/'spectral_12_xH.jsonl').read_text())
    alpha=z['walsh_peak'][1];row=next(r for r in z['data'] if r[0]==alpha)
    T,A,B,base=table(Model(12),'xH',6);r,c=np.indices(T.shape,dtype=np.uint64)
    inp=(((np.bitwise_count(r&row[2])^np.bitwise_count(c&row[3]))&1)^(row[4]<0))
    actual=np.bitwise_count(T&alpha)&1
    error=inp!=actual
    label=syndrome(Model(12),np.array([INST[12]['offset_seed']],np.uint64),'xH')[0]
    result=[]
    for s in range(2):
        direct=(inp==s)
        repaired=direct|(error&(actual==s))
        assert np.all(repaired[actual==s])
        result.append(dict(parity=s,fast_pairs=int(direct.sum()),repair_pairs=int((repaired&~direct).sum()),
                        missed_preimages=int((~direct&(actual==s)).sum()),targets_with_miss=len(np.unique(T[~direct&(actual==s)]))))
    # Timed online join with cached independent row/column prediction and explicit
    # exception coordinates, including normal full mixer verification of every candidate.
    m=Model(12);vals=mat(tables(A),np.arange(64,dtype=np.uint64))[:,None]^mat(tables(B),np.arange(64,dtype=np.uint64))[None,:]
    tids=np.random.default_rng(907).integers(0,4096,256,dtype=np.uint64);start=time.perf_counter()
    banks=[np.r_[vals[inp==s],vals[error&(actual==s)]] for s in range(2)]
    prep=time.perf_counter()-start
    start=time.perf_counter();matches=[]
    for t in tids:
        seeds=banks[parity(int(t)&alpha)];matches.append(sorted(seeds[syndrome(m,seeds,'xH')==t].tolist()))
    online=time.perf_counter()-start;start=time.perf_counter()
    for t,expect in zip(tids,matches):
        v=vals.ravel();assert sorted(v[syndrome(m,v,'xH')==t].tolist())==expect
    brute=time.perf_counter()-start
    return dict(n=12,alpha=alpha,xi=row[2:4],correlation=abs(row[4])/4096,exception_preprocessing_pairs=4096,errors=int(error.sum()),
        online=result,bench_targets=len(tids),bank_sec=prep,online_sec=online,brute_sec=brute)
if __name__=='__main__':dump('filter_bench.jsonl',[run()])
