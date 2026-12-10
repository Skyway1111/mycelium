"""Verify independent counts and aggregate exact record floors."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
import json
import math


def read(name):
    return [json.loads(line) for line in Path(name+'.jsonl').read_text().splitlines()]


def records(d,maximum):
    # For fixed sum and count the product is largest at difference at most one.
    least=1 << d
    for k in range(2,maximum+1):
        s=k
        while True:
            a,b=divmod(s,k)
            if a**(k-b)*(a+1)**b >= 1<<d:
                least=min(least,s)
                break
            s+=1
    return least


def main():
    data={}
    prior=json.loads(Path('../xsetseed_astra_track2/fiber_count.json').read_text())
    census=read('fine')
    data['census']={}
    for row in prior:
        n=row['n']
        assert sum(v*(1<<int(d)) for d,v in row['fibers'].items())==1<<n
        if n==64:
            data['model_floors']={k:sum(freq*records(int(d),k) for d,freq in row['fibers'].items()) for k in (1,2,3,4)}
            data['power_two_floors']={k:sum(freq*min((j-d%j)*(1<<(d//j))+(d%j)*(2<<(d//j)) for j in range(1,k+1)) for ds,freq in row['fibers'].items() for d in [int(ds)]) for k in (1,2,3,4)}
            continue
        data['census'][n]={}
        for k in (2,3,4):
            c=[v for v in census if v['n']==n and v['lists']==k]
            total=sum(v['fibers'] for v in c)
            assert total==sum(f for d,f in row['fibers'].items() if int(d)>=k)
            data['census'][n][k]={'eligible':total,'with_active_key':sum(v['fibers'] for v in c if v['active']),'max_active':max(v['active'] for v in c)}
    data['edges']={}
    for e in read('edges'):
        n=e['n']
        if e['mode'] not in ('u','v','y','w','x'):continue
        assert all(z.bit_count()==n-1 for z in e['cross_edges']+e['strict_edges'])
        data['edges'][n]=data['edges'].get(n,0)+1
    rows=read('products')
    assert all(e['exact'] for e in rows)
    adaptive=read('neutral')
    assert all(e['exact'] and not e['xor_dim'] and e['strict_dim']<=0 for e in adaptive)
    data['neutral_cases']=len(adaptive)
    data['coarse']={}
    for n in (12,16,20,24):
        c=[r for r in read('coarse') if r['n']==n]
        data['coarse'][n]={'classes':len({r['D_low'] for r in c}),'cases':len(c),'max_dim':max(v['xor_dim'] for v in c)}
    assert all(v['xor_upper']==0 and v['strict_upper']<=0 for v in read('coarse64'))
    data['coarse64_cases']=len(read('coarse64'))
    for n in (32,36):
        d=json.loads(Path(f'diagram{n}.json').read_text())
        assert d['support']==json.loads(Path('bitmap64.json').read_text())['prefix_support'][n]
    obs=[v for v in read('smallfaces') if v['lists']==4]
    data['faces']={}
    for n in (12,16,20,24,64):
        v=next(x for x in obs if x['n']==n and min(x['side_active'])>0)
        data['faces'][n]={k:v[k] for k in ('trial','base','key','active','side_active')}
    bench=defaultdict(list)
    for v in read('bench'):
        assert v['solutions']==1
        bench[v['method']].append(v['seconds'])
    data['bench_medians']={k:median(t) for k,t in bench.items()}
    N=1<<64
    S=40106721235
    data['numeric']={'log2_bits_decimal':math.log2(24_000_000_000*8),'log2_records_decimal':math.log2(24_000_000_000//16),
        'random_function_all_set_best':math.exp((N-(1<<55))*math.log1p(-1/N)),
        'random_function_hit':-math.expm1((1<<55)*math.log1p(-1/N)),
        'support_probability':S/N,'record_floors_log2':{k:math.log2(v) for k,v in data['model_floors'].items()}}
    print(json.dumps(data,indent=2))


if __name__=='__main__':
    main()
