import json,math,statistics
from collections import defaultdict
from common import basis,instance
def read(f):return list(map(json.loads,open(f+'.jsonl')))
def slope(x,y):
    xx=statistics.mean(x);yy=statistics.mean(y)
    return sum((a-xx)*(b-yy) for a,b in zip(x,y))/sum((a-xx)**2 for a in x)
def fit(rows,key):
    return slope([r['n'] for r in rows],[math.log2(r[key]) for r in rows])
summary={'solvers':{},'sat':{}}
for f in ['lift','physical','scan']:
    rows=read(f);out=[]
    for n in sorted({r['n'] for r in rows}):
        a=[r for r in rows if r['n']==n]
        p=dict(n=n)
        for key,fun in [('leaves',lambda r:r['tree_levels'][-1]),('visits',lambda r:sum(r['tree_levels'])),('seconds',lambda r:r['seconds']),('verified',lambda r:r['verified']),('largest_slice',lambda r:r['largest_slice'])]:
            if key in ('leaves','visits') and n<=32 and f=='scan':p[key]=1<<n
            else:
                try:p[key]=statistics.median([fun(r) for r in a])
                except KeyError:pass
        out.append(p)
    small=[r for r in out if r['n']<=32]
    summary['solvers'][f]=dict(medians=out,slopes={k:fit(small,k) for k in ['leaves','seconds']})
for engine in ['z3','cadical','cms']:
    if engine=='cms':
        raw=read('cms_native')
        rows=[dict(n=r['n'],seconds=r['checks'][-1]['seconds'],conflicts=r['checks'][-1]['conflicts'],
            first_conflicts=r['checks'][0]['conflicts'],complete=True) for r in raw]
    else:
        raw=[r for r in read('sat_'+engine) if r['n']<24]+read('sat_long_'+engine)
        rows=[dict(n=r['n'],seconds=r['solve_seconds'],conflicts=next(iter(r['checks'][-1][2].values())),
                   first_conflicts=next(iter(r['checks'][0][2].values())),complete=(r['checks'][-1][0]=='unsat')) for r in raw]
    out=[]
    for n in sorted({r['n'] for r in rows}):
        a=[r for r in rows if r['n']==n]
        r=dict(n=n,complete=sum(z['complete'] for z in a),trials=len(a))
        for k in ['seconds','conflicts','first_conflicts']:r[k]=statistics.median(v[k] for v in a)
        out.append(r)
    complete=[r for r in out if r['complete']==r['trials']]
    summary['sat'][engine]=dict(medians=out,first_conflicts_slope=fit(out,'first_conflicts'),
              complete_time_slope=fit(complete,'seconds'),complete_last_counter_slope=fit(complete,'conflicts'))
union=read('block_union64')[-1]
p=union['sum_sizes'];q=union['sum_ordered_intersections']
summary['union']=dict(**union,certified_lower_bound=(p*p+q-1)//q,log2=math.log2(p*p/q))
summary['global_pruning']={}
for r in read('allhulls'):
    first=next(i for i,g in enumerate(r['depths']) if g['outside'])
    summary['global_pruning'].setdefault(r['n'],[]).append(first)
rows,d,t,seed,s=instance(64)
summary['bottom_support']=[dict(k=k,higher_column_rank=(64-k)+len(basis(r>>k for r in rows[:k])),equations=k-len(basis(r>>k for r in rows[:k])),y_bits=min(64,k+s)) for k in range(28,38)]
print(json.dumps(summary,indent=2))

