"""Audit all four exhaustive runs, then export paired timings and individual states."""
import csv
import json
import re
from collections import Counter
from math import log2
from statistics import mean,median
from bench import HERE,LOG,outputs,targets


def read(engine,i):
    return json.loads((LOG/f'{engine}-{i}.json').read_text())


def verify():
    rows=[]
    hits=[]
    for i,(plant,pair) in enumerate(targets()):
        records={k:read(k,i) for k in ('gpu','cpu','reference','collector')}
        for r in records.values():
            assert tuple(map(lambda v:int(v,16),r['pair']))==pair
        sets={k:{tuple(int(x,16) for x in s) for s in v['states']} for k,v in records.items()}
        truth=sets['cpu']
        assert truth==sets['collector']==sets['gpu'] and sets['reference']<=truth
        assert plant is None or plant in truth
        assert all(outputs(*s)==pair for s in truth)
        def transcripts(engine):
            text=(LOG/f'{engine}-{i}.txt').read_text()
            batches=[int(n) for n in re.findall(r'Batch complete\. Tested\s+(\d+) inputs',text)]
            assert batches==[i*(1<<31) for i in range(1,513)]
            return {int(g,16):(int(a,16),int(b,16)) for g,a,b in re.findall(
                r'guess 0x(\w+)\s+result_lo:0x(\w+)\s+result_hi:0x(\w+)',text)}
        original=transcripts('reference')
        retained=transcripts('collector')
        assert all(retained[g]==s for g,s in original.items())
        by_batch=Counter(g>>31 for g in retained)
        visible=Counter(g>>31 for g in original)
        assert all(visible[b]==n%8 for b,n in by_batch.items())
        assert len(original)==records['reference']['raw_hits']
        assert len(retained)==records['collector']['raw_hits']
        states=sorted(truth)
        group='collision' if i==0 else 'uniform-empty' if plant is None else 'native'
        row=dict(target=i,group=group,output0=f'0x{pair[0]:016x}',output1=f'0x{pair[1]:016x}',
                 planted_lo=f'0x{plant[0]:016x}' if plant else '',planted_hi=f'0x{plant[1]:016x}' if plant else '')
        for engine,r in records.items():row[engine+'_seconds']=f"{r['nanoseconds']/1e9:.9f}"
        row.update(speedup=f"{records['reference']['nanoseconds']/records['gpu']['nanoseconds']:.9f}",
                   gpu_nodes=records['gpu']['nodes'],cpu_nodes=records['cpu']['nodes'],
                   reference_leaves=records['reference']['nodes'],states=len(truth),stock_states=len(sets['reference']),
                   stock_raw_hits=records['reference']['raw_hits'],collector_raw_hits=records['collector']['raw_hits'],wrapped_stock_batches=sum(n>=8 for n in by_batch.values()))
        optional=LOG/f'frontier-{i}.json'
        if optional.is_file():
            uncapped=read('frontier',i)
            assert {tuple(int(x,16) for x in s) for s in uncapped['states']}==truth
            row['uncapped_gpu_seconds']=f"{uncapped['nanoseconds']/1e9:.9f}"
            row['uncapped_gpu_nodes']=uncapped['nodes']
        else:
            row['uncapped_gpu_seconds']=row['uncapped_gpu_nodes']=''
        rows.append(row)
        for lo,hi in states:
            hits.append(dict(target=i,lo=f'0x{lo:016x}',hi=f'0x{hi:016x}',
                             planted=int((lo,hi)==plant),gpu=1,cpu=1,collector=1,stock=int((lo,hi) in sets['reference'])))
    for path, data in [('timings.csv',rows),('solutions.csv',hits)]:
        with (HERE/path).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
    fresh=rows[1:9]
    for engine in ('gpu','reference','cpu','collector'):
        secs=[float(r[engine+'_seconds']) for r in fresh]
        print(f'{engine} fresh mean {mean(secs):.9f} median {median(secs):.9f}')
    print('fresh total-time speedup',sum(float(r['reference_seconds']) for r in fresh)/sum(float(r['gpu_seconds']) for r in fresh))
    print('fresh mean of speedups',mean(float(r['speedup']) for r in fresh))
    print('fresh mean logical nodes',mean(r['gpu_nodes'] for r in fresh),'log2',log2(mean(r['gpu_nodes'] for r in fresh)))
    print('solutions',len(hits),'stock omissions',sum(1-h['stock'] for h in hits))
    return rows

if __name__=='__main__':verify()
