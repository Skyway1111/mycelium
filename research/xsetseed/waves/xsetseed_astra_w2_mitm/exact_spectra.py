from common import *
import gzip,sys,time
sys.path.append(str(ROOT.parent/'xsetseed_astra_way1'/'mathdeps'))
from flint import fmpz_mat
for n in map(int,sys.argv[1:]):
    for f in sorted(ROOT.glob(f'spectral_{n}_*.jsonl')):
        r=json.loads(f.read_text());T=np.load(ROOT/f'spectrum_{n}_{r["where"]}.npz')['map']
        start=time.perf_counter()
        dest=ROOT/f'gram_{n}_{r["where"]}.jsonl.gz'
        with gzip.open(dest,'wt',compresslevel=2) as fp:
            for alpha,*_ in r['data']:
                S=1-2*(np.bitwise_count(T&alpha)&1).astype(np.int64)
                G=S@S.T
                coeffs=list(map(str,fmpz_mat(G.tolist()).charpoly().coeffs()))
                print(json.dumps([alpha,coeffs],separators=(',',':')),file=fp)
        print(n,r['where'],round(time.perf_counter()-start,3),flush=True)
