from pathlib import Path
import json
import random
import subprocess

here=Path(__file__).resolve().parent


def rank(words):
    basis={}
    for w in words:
        while w:
            pos=w.bit_length()-1
            if pos not in basis:
                basis[pos]=w
                break
            w^=basis[pos]
    return len(basis)


def audit(n,r):
    a,b=(30*n+32)//64,(27*n+32)//64
    q=(n-b)//2
    p=n-q
    mask=(1<<n)-1
    rng=random.Random(10489+1000*n+r)
    k1=rng.getrandbits(n)|1
    k2=rng.getrandbits(n)|1
    g=rng.getrandbits(n)
    planted=rng.getrandbits(n)
    def branch(u):
        y=k1*(u^(u>>a))&mask
        w=y^(y>>b)
        return y,w,k2*w&mask
    yl,wl,xl=branch(planted)
    yh,wh,xh=branch((planted+g)&mask)
    delta=(yh-yl)&((1<<r)-1)
    while True:
        rows=[(rng.getrandbits(n)&~1,rng.getrandbits(n)&~2) for _ in range(n)]
        if rank([l|(h<<n) for l,h in rows])!=n:
            continue
        hi_rank=rank([(l>>p)|((h>>q)<<q) for l,h in rows])
        if n<64 or hi_rank==n:
            break
    t=sum((((l&xl).bit_count()+(h&xh).bit_count())%2)<<i for i,(l,h) in enumerate(rows))
    data=f'{n} {r} {delta:x} {k1:x} {k2:x} {g:x} {t:x}\n'+''.join(f'{l:x} {h:x}\n' for l,h in rows)
    extra=[]
    if n==64:
        lm,hm=(1<<p)-1,(1<<q)-1
        extra=[f'{x:x}' for x in (lm,wl&lm,hm,wh&hm)]
        # Full-rank high columns give a unique completion of these locked prefixes.
        expected=[planted]
    else:
        raw=subprocess.run([here/'raw_scan'],input=data,text=True,check=True,capture_output=True)
        expected=sorted(int(v,16) for v in raw.stdout.splitlines())
    res=subprocess.run([here/'arbitrary',*extra],input=data,text=True,capture_output=True,check=True)
    actual=sorted(int(v,16) for v in res.stdout.splitlines())
    assert actual==expected and planted in actual,(n,r)
    return dict(n=n,r=r,high_rank=hi_rank,
                left_rank=rank([l for l,h in rows]),right_rank=rank([h for l,h in rows]),
                raw_oracle=n<64,solutions=len(actual),equal=True)


if __name__=='__main__':
    for n in [*range(12,29),64]:
        b=(27*n+32)//64
        q=(n-b)//2
        print(json.dumps(audit(n,b+q)),flush=True)
    for n,r in [(12,0),(14,3),(16,9),(18,18),(64,44)]:
        print(json.dumps(audit(n,r)),flush=True)
