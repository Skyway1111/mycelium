import csv,json,math,statistics,collections
from pathlib import Path
def rd(n):return list(csv.DictReader(open(n)))
def js(n):return json.load(open(n))
allm=[]
for n in (12,16,20,24,28):
    for d in (0,1,2):
        r=min((r for r in rd(f'masks{n}.csv') if sum(int(r[k],16).bit_count() for k in ('left','right'))==n+d),key=lambda r:int(r['occupied']))
        allm.append(dict(n=n,d=d,left=r['left'],right=r['right'],words=int(r['occupied'])))
agg=collections.defaultdict(list)
for v in rd('swaps.csv'):agg[v['side'],v['kind'],v['remove'],v['add']].append((float(v['fraction']),float(v['reference'])))
ratios=sorted((sum(x for x,y in v)/sum(y for x,y in v),k) for k,v in agg.items())
best=ratios[0][1]
hr=[r for r in rd('swap_holdout.csv') if tuple(r[x] for x in ('side','kind','remove','add'))==best]
data=dict(coordinate_winners=allm,native_singles=len(agg),min_paired_ratio=ratios[0][0],swap_best=best,
          holdout_n=len(hr),holdout_candidate=statistics.mean(float(r['fraction']) for r in hr),holdout_reference=statistics.mean(float(r['reference']) for r in hr),
          prefix_winners=[min((r for r in js('prefix_all.json') if r['n']==n and r['d']==d),key=lambda r:r['words']) for n in (12,16,20,24,28,64) for d in (0,1,2,4)],
          timing_seconds={m:statistics.median(r['seconds'] for r in map(json.loads,open('bench.jsonl')) if r['mode']==m) for m in (0,1,2)})
Path('summary.json').write_text(json.dumps(data,indent=1)+'\n')
