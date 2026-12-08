import json,random,subprocess
from pathlib import Path
from mixed import Mixed
with open('mixed_checks.jsonl','w',buffering=1) as o:
    for n in [*range(12,25),28,64,64]:
        l=(n+3)//4;r=n-l-1;m=(1<<n)-1;free=m;base=0
        if n==64:
            rng=random.Random(124+o.tell())
            free=sum(1<<i for i in rng.sample(range(64),18));base=rng.getrandbits(64)
        z=Mixed(n,l,r,m^free,base).count();path=Path('mixed.tmp')
        direct=int(subprocess.check_output(['./oracle',str(n),str(l),str(r),f'{free:x}',f'{base:x}',str(path),'mixed']))
        path.unlink();assert direct==z
        print(json.dumps(dict(n=n,left=l,right=r,free=hex(free),base=hex(base),words=z)),file=o)
