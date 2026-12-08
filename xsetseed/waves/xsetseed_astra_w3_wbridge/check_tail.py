from pathlib import Path
from tail import histogram,bound
import random,subprocess,json
out=[];rng=random.Random(8873)
for n in [*range(12,25),28,64,64]:
    m=(1<<n)-1;l=(n+3)//4;r=n-2-l
    f=m if n<64 else sum(1<<i for i in rng.sample(range(64),18));base=rng.getrandbits(n)&~f
    rows=(6,9);cap=bound(histogram(n,l,r,2,m^f,base),rows)
    path=Path('tail.tmp')
    actual=int(subprocess.check_output(['./oracle',str(n),str(l),str(r),f'{f:x}',f'{base:x}',str(path),'69']))
    path.unlink();assert actual<=cap
    out.append(dict(n=n,left=l,right=r,rows=rows,free=hex(f),base=hex(base),actual=actual,upper=cap))
Path('tail_checks.json').write_text(json.dumps(out,indent=1)+'\n')
