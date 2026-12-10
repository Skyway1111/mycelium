from pathlib import Path
import os,json,subprocess,statistics,random
modes=[0,1,2]*5;rng=random.Random(1623);rng.shuffle(modes)
with open('bench.jsonl','w',buffering=1) as out:
 for mode in modes:
    n=64;k=5;seed=231
    r0=random.Random(seed);u=r0.getrandbits(n)
    result=json.loads(subprocess.check_output(['./bridge','64','5',f'cases/64-dense-{seed}.txt','26','0',f'{u:x}'],env=dict(os.environ,BRIDGE_FILTER=str(mode))))
    assert f'{u:x}' in result['hits']
    print(json.dumps(dict(mode=mode,**result)),file=out)
