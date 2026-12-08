from common import *
import gzip,os,time,math
# Each stored record is an original seed. Classification and the full affine rank
# can be rechecked without the generator or a physical prefix-language table.
def measure(k=33,regen=False):
    n=64;p=k+27;h=n-p;N=1<<64
    m=Model(n); low=(1<<k)-1
    dirs=np.array([unshift(i<<p,30,n) for i in range(1<<h)],np.uint64)
    path=ROOT/('native_nonrepresentatives.bin' if k==33 else f'native_nonrepresentatives{k}.bin')
    trials,block=4096,84; need=trials*block
    def filter_nonrep(z):
        g=z>>p; rep=z^dirs[g]; y=z+G; key=(y^(y>>30))&((1<<p)-1)
        valid=np.zeros(len(z),bool)
        for j,d in enumerate(dirs):
            v=(rep^d)+G
            valid|=(j<g)&(((v^(v>>30))&((1<<p)-1))==key)
        return valid
    if regen or not path.exists():
        chunks=[];got=0
        while got<need:
            s=np.frombuffer(os.urandom(8*(1<<16)),dtype='<u8')
            a=s[filter_nonrep(s)];chunks.append(a);got+=len(a)
        np.concatenate(chunks)[:need].astype('<u8').tofile(path)
    seeds=np.fromfile(path,dtype='<u8');assert len(seeds)==need and np.all(filter_nonrep(seeds))
    assert len(np.unique(seeds))==need
    L=m.mix(seeds)&low;R=m.mix(seeds+G)&low
    from collections import Counter
    counts=Counter()
    for i in range(0,need,block):
        vectors=[(1<<(2*k))|(int(r)<<k)|int(l) for l,r in zip(L[i:i+block],R[i:i+block])]
        counts[len(span(vectors))]+=1
    # Choose the fixed no-fail Clopper-Pearson interval only on an all-success run.
    # Otherwise use a binomial lower bound from an exact finite tail.
    success=counts[2*k+1];fail=trials-success;alpha=1e-15
    def tail(q):
        # P[rank successes >= observed] = P[failures <= fail].
        if q==0:return 0.
        if q==1:return 1.
        logs=[math.lgamma(trials+1)-math.lgamma(j+1)-math.lgamma(trials-j+1)+j*math.log1p(-q)+(trials-j)*math.log(q) for j in range(fail+1)]
        peak=max(logs);return math.exp(peak)*sum(math.exp(l-peak) for l in logs) if peak>-740 else 0.
    lo,hi=0.,1.
    for _ in range(65):
        mid=(lo+hi)/2
        if tail(mid)>alpha:hi=mid
        else:lo=mid
    census=next(z for z in map(json.loads,(ROOT/'classes.jsonl').read_text().splitlines()) if (z['n'],z['k'])==(64,k))
    groups=census['groups'];strata=[]
    for delta in range(max(0,64-2*k),2*(64-k)+1):
        r=2*k-64+delta
        def sufficient(pout):
            if r==0:return 1.
            return 1-sum(math.comb(block,j)*pout**j*(1-pout)**(block-j) for j in range(r))
        l,u=0.,1.
        if r:
            for _ in range(65):
                mid=(l+u)/2
                if sufficient(mid)>lo:u=mid
                else:l=mid
        algebraic=sum(w*max(0,s-1-(1<<delta)) for s,w in enumerate(census['hist']))
        det=max(algebraic,r*success);confidence=max(algebraic/N,l*(N-groups)/N)
        strata.append(dict(delta=delta,r=r,deterministic_skips=det,confidence_saved_fraction=confidence))
    exact_skips=min(s['deterministic_skips'] for s in strata)
    saved_frac=min(s['confidence_saved_fraction'] for s in strata)
    return dict(n=n,k=k,block_size=block,trials=trials,rank_histogram=counts,exact_skips=exact_skips,
        exact_worst_evaluations=N-exact_skips,alpha=alpha,rank_prob_lower=lo,strata=strata,
        universal_saved_fraction=saved_frac,log_universal_visits_upper=math.log2(N*(1-saved_frac)))
if __name__=='__main__':dump('universal.jsonl',[measure(33),measure(32)])
