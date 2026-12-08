"""Use dual support witnesses to construct primal generalized-weight upper bounds."""
from instance import *
import subprocess
rows,_=make(64);m=(1<<64)-1
gen=systematic(rows,64,0)
dual=[(1<<(64+i))|sum(((w>>(64+i))&1)<<j for j,w in enumerate(gen)) for i in range(64)]
where=ROOT/'dual';where.mkdir(exist_ok=True)
with (where/'matrix64.txt').open('w') as f:
    for side in range(2):
        for w in systematic(dual,64,side):print(format((w>>(64*(1-side)))&m,'x'),file=f)
best={}
for el in (6,7,8,9,10,12,13):
    p=subprocess.run([str(ROOT/'flats'),str(el),'240'],cwd=where,check=True,capture_output=True,text=True)
    high,low=p.stdout.splitlines()[-1].split()[2:4]
    z=subprocess.run([str(ROOT/'flats'),str(el),'1200',high,low],cwd=where,check=True,capture_output=True,text=True)
    (where/f'flat{el}.txt').write_text(p.stdout+z.stdout)
    v=z.stdout.splitlines()[-1].split();mask=int(v[3],16)|(int(v[2],16)<<64)
    assert len(short(dual,mask))>=el
    for k in REPORT_K:
        size=64-k+el
        if mask.bit_count()>size:continue
        t=mask
        while t.bit_count()<size:t|=(~t)&(t+1)
        s=((1<<128)-1)^t
        assert len(short(rows,s))>=k
        if k not in best or s.bit_count()<best[k].bit_count():
            best[k]=s
            (ROOT/f'sub{k}_dual.txt').write_text(f'{k} {s.bit_count()} {s>>64:x} {s&m:x}\n')
