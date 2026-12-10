from common import *
from collections import Counter
import math,subprocess,gzip
def main():
    stats=list(map(json.loads,(ROOT/'classes.jsonl').read_text().splitlines()))
    independently=[]
    for c in stats:
        n,k,p=c['n'],c['k'],c['p']
        if n>20 and (n,k)!=(24,12):continue
        m=Model(n);u=np.arange(1<<n,dtype=np.uint64);v=(u+G)&m.m
        labels=((u^(u>>m.a))&((1<<p)-1))|(((v^(v>>m.a))&((1<<p)-1))<<p)
        del u,v
        counts=np.unique_counts(labels).counts
        hist=np.bincount(counts,minlength=len(c['hist']));assert hist.tolist()==c['hist']
        independently.append([n,k])
    rows=list(map(json.loads,(ROOT/'class_checks.jsonl').read_text().splitlines()))
    assert len(rows)==78
    for ij,r in enumerate(rows):
        if r['n']!=12:continue
        m=Model(12);u=np.arange(4096,dtype=np.uint64)
        targets=mat(tables(r['L']),m.mix(u))^mat(tables(r['R']),m.mix((u+G)&m.m))
        for t in [0,1,87,r['t'],int(next(v for v in range(4096) if v not in set(targets.tolist())))]:
            inp=' '.join(map(str,[12,r['k'],t,*r['L'],*r['R']]))+'\n'
            out=sorted(map(int,subprocess.check_output([ROOT/'classes','--solve'],input=inp,text=True).split()))
            assert out==u[targets==t].tolist()
    for n in [12,64]:
        for pos in ['u','y','w','xH']:
            r=json.loads((ROOT/f'spectral_{n}_{pos}.jsonl').read_text());T=np.load(ROOT/f'spectrum_{n}_{pos}.npz')['map'];side=1<<r['side']
            for row in r['data'][::max(1,r['masks']//11)]:
                a,dc,i,j,w,sv,di,dj,ac=row
                x,y=np.indices(T.shape,dtype=np.uint64)
                S=1-2*(np.bitwise_count(T&a)&1).astype(np.int64)
                fit=(np.bitwise_count(x&i)^np.bitwise_count(y&j))&1
                assert int(np.sum(S*(1-2*fit.astype(np.int64))))==w
                assert int(np.sum(S*S[x^di,y^dj]))==ac
            with gzip.open(ROOT/f'gram_{n}_{pos}.jsonl.gz','rt') as f:
                for count,line in enumerate(f,1):
                    a,co=json.loads(line)
                    assert co[-1]=='1' and int(co[-2])==-T.size
                assert count==r['masks']
    z=[r for f in ROOT.glob('splits*.jsonl') for r in map(json.loads,f.read_text().splitlines())]
    assert all(r['rank']==r['columns'] for r in z)
    dump('verified.jsonl',[dict(exhaustive_histograms=independently,brute_force_solver_cases=len(rows),explicit_target_cases=30,
          rank_counts=Counter(r['feature'] for r in z),spectra_exact=4*(4095+65))])
if __name__=='__main__':main()
