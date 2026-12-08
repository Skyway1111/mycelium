"""Pair-cluster percentile bootstrap of arithmetic means, fixed seed."""
import csv
import json
import math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
rng=np.random.default_rng(375109)
def read(pattern):
    return [r for f in sorted((HERE/"results").glob(pattern)) for r in csv.DictReader(f.open())]
def boot(values,other=None,log=False):
    x=np.asarray(values,float)
    ids=rng.integers(len(x),size=(50000,len(x)))
    point=x.mean(); replicates=x[ids].mean(axis=1)
    if other is not None:
        y=np.asarray(other,float)
        point/=y.mean()
        replicates/=y[ids].mean(axis=1)
    interval=np.quantile(replicates,[.025,.975])
    numbers=[point,*interval]
    return [round(math.log2(v) if log else v,6) for v in numbers]
def col(rows,key):return [float(r[key]) for r in rows]

results={}
for mode in ('full','packed'):
    rows=read('held-'+mode+'-*.csv')
    assert len({(r['lo'],r['hi']) for r in rows})==len(rows)==64
    brute=read('dynamic-'+mode+'-bench.csv')
    result={'pairs':len(rows),'log2_nodes':boot(col(rows,'nodes'),log=True),
            'log2_probe_calls':boot(col(rows,'closure_calls'),log=True),
            'exact_benchmark_nodes':sum(int(r['nodes']) for r in brute),
            'exact_benchmark_seconds':sum(col(brute,'seconds')),
            'restricted_nodes_per_second':boot(col(brute,'nodes'),col(brute,'seconds'))}
    comp=read('compiled-'+mode+'.csv')
    if comp:
        assert len(comp)==64
        result['compiled']={'log2_nodes':boot(col(comp,'estimated_nodes'),log=True),
            'projected_seconds':boot(col(comp,'estimated_seconds')),
            'nodes_per_second':boot(col(comp,'exact_nodes'),col(comp,'subtree_seconds')),
            'exact_sample_nodes':sum(int(r['exact_nodes']) for r in comp),
            'exact_sample_seconds':sum(col(comp,'subtree_seconds'))}
    results[mode]=result
rows=read('learned-packed-?.csv')
if rows:
    assert len({(r['lo'],r['hi']) for r in rows})==len(rows)==64
    results['packed']['learned']={'log2_nodes':boot(col(rows,'nodes'),log=True),
                                 'log2_probe_calls':boot(col(rows,'closure_calls'),log=True)}
print(json.dumps(results,indent=2))
