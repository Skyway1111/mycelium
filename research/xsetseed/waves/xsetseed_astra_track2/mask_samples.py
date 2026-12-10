"""Estimate full-width round-one XOR support and entropy using exact atom masses."""
import concurrent.futures,json,math,random,statistics,subprocess
from model import pair
def batch(masks):
    out=subprocess.check_output(['./coupled','first','64',str((1<<64)-1)],input=''.join(f'{w}\n' for w in masks),text=True)
    records=list(map(json.loads,out.splitlines()))
    assert len(records)==len(masks) and all(a['complete'] and a['beta']==w for a,w in zip(records,masks))
    return records
def run():
    rng=random.Random(348944);words=[]
    for i in range(1024):
        words.append(rng.getrandbits(64))
        y,h,*_=pair(rng.getrandbits(64),64);words.append(y^h)
    blocks=[words[i:i+32] for i in range(0,len(words),32)]
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        records=[v for group in pool.map(batch,blocks) for v in group]
    with open('mask_atoms.jsonl','w') as f:
        for i,v in enumerate(records):print(json.dumps(dict(draw='seed' if i%2 else 'word',**v)),file=f)
    unit=records[::2];seed=records[1::2];n=len(unit);p=sum(bool(v['freq']) for v in unit)/n;z=1.96
    center=(p+z*z/2/n)/(1+z*z/n);rad=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    l=[math.log2(v['freq']) for v in seed];bound=math.log2(json.load(open('xor64_low16.json'))['max_count'])
    return dict(each=n,positive=int(n*p),support_fraction=p,support_wilson95=[center-rad,center+rad],
                shannon=64-statistics.mean(l),monte_carlo_se=statistics.stdev(l)/math.sqrt(n),
                hoeffding99_radius=bound*math.sqrt(math.log(200)/(2*n)),total_nodes=sum(v['nodes'] for v in records))
if __name__=='__main__':print(json.dumps(run(),indent=1))
