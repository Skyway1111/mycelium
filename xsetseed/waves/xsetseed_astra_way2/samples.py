"""Uniform full-rank dense samples. Coordinate splits only accelerate the distance certificate."""
import subprocess
from instance import *
from collections import Counter

def sample(seed):
    rng=random.Random(seed)
    while True:
        rows=[rng.getrandbits(128) for _ in range(64)]
        if len(basis(rows))==64:break
    perm=list(range(128))
    m=(1<<64)-1
    for tries in range(1,2049):
        rng.shuffle(perm)
        g=[sum(((w>>j)&1)<<i for i,j in enumerate(perm)) for w in rows]
        if len(basis(w&m for w in g))==len(basis(w>>64 for w in g))==64:break
    else:raise ValueError('no split')
    where=ROOT/'samples'/str(seed);where.mkdir(parents=True,exist_ok=True)
    (where/'input.json').write_text(json.dumps(dict(seed=seed,rows=list(map(hex,rows)),permutation=perm)))
    with (where/'matrix64.txt').open('w') as f:
        for side in range(2):
            for w in systematic(g,64,side):print(format((w>>(64*(1-side)))&m,'x'),file=f)
    with (where/'exact17.txt').open('w') as f:
        res=subprocess.run([str(ROOT/'weights'),'exact','64','17','0'],cwd=where,stdout=f,stderr=subprocess.PIPE,text=True,check=True)
    ws=sorted((int(l,16)|(int(h,16)<<64) for h,l in map(str.split,(where/'exact17.txt').read_text().splitlines())),key=int.bit_count)
    dims={w:len(basis(x for x in ws if x.bit_count()<=w)) for w in (14,15,16,17)}
    canonical=systematic(g,64,0)
    for w in ws:
        encoded=0
        for j,r in enumerate(canonical):
            if w>>j&1:encoded^=r
        assert encoded==w
    return dict(seed=seed,tries=tries,distance=ws[0].bit_count() if ws else None,counts=Counter(x.bit_count() for x in ws),dims=dims,log=res.stderr.strip())
if __name__=='__main__':
    for seed in range(241301,241307):print(json.dumps(sample(seed)),flush=True)
