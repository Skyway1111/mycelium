import random
from pathlib import Path

def rank(rows):
    b={}
    for x in rows:
        while x:
            i=x.bit_length()-1
            if i not in b:
                b[i]=x
                break
            x ^= b[i]
    return len(b)

def lin(rows,x):
    return sum((((r&x).bit_count()&1)<<i) for i,r in enumerate(rows))

for n in [12,16,20,24,28,64]:
    rng=random.Random(0xaced70+n*1237)
    while True:
        rows=[rng.getrandbits(n) for _ in range(n)]
        if rank(rows)==n: break
    plant=rng.getrandbits(n)
    Path(f"matrix{n}").write_text("\n".join(map(str,[plant,*rows]))+"\n")
    # For BJ = LU all leading square minors are invertible.
    lo=[(1<<i)|rng.getrandbits(i) for i in range(n)]
    hi=[((rng.getrandbits(n-i-1)*2+1)<<i) for i in range(n)]
    hard=[]
    for r in lo:
        z=0
        for i in range(n):
            if r>>i&1: z^=hi[i]
        hard.append(int(f"{z:0{n}b}"[::-1],2))
    assert rank(hard)==n
    Path(f"flag{n}").write_text("\n".join(map(str,[plant,*hard]))+"\n")

