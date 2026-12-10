"""Independent exact one-step carry and polar-rank checks on physical word slices."""
from random import Random
import csv
from pathlib import Path

rng = Random(0x728B91)
taps64 = 0xd1b54a32d192ed03

def rank(xs):
    pivots = {}
    for x in xs:
        while x:
            i = x.bit_length()
            if i not in pivots:
                pivots[i] = x
                break
            x ^= pivots[i]
    return len(pivots)

def check(n):
    b = (27*n+32)//64
    mask = 2**n-1
    k = taps64 & mask
    taps = [j for j in range(n) if k>>j & 1]
    def column(w):
        low, high = 0, 0
        for j in taps:
            z = (w << j) & mask
            high ^= low & z
            low ^= z
        return low,high
    inv = 1
    for i in range(1,n):
        inv ^= ((column(inv)[0]>>i)&1)<<i
    def pre(x):
        carryless = 0
        while x:
            bit = x & -x
            carryless ^= bit*inv
            x -= bit
        w = carryless & mask
        y = w
        while w>>b:
            w >>= b
            y ^= w
        return y
    q = (n-(30*n+32)//64)//2
    total = 0
    for s in ([q,n-q,58] if n==64 else [q,n-q]):
        free = sorted(rng.sample(range(s,n),min(6,n-s)))
        fixed = mask ^ sum(1<<j for j in free)
        def syndrome(x):
            return pre(x)&fixed
        w = [0]
        for j in free:
            step=(1<<j)^((1<<j)>>b)
            w += [t^step for t in w]
        h = len(free)
        pairs = len(w)**2
        image = [column(t)[0] for t in w]
        assert all(not syndrome(t) for t in image)
        # Kernel dimensions using only basis partners for v.
        homogeneous = 0
        for u,x in enumerate(image):
            columns = [syndrome((x&image[1<<j]) ^
                                column(w[u]&w[1<<j])[0]) for j in range(h)]
            homogeneous += 1<<(h-rank(columns))
        for test in range(5):
            z = rng.randrange(1<<n) if test else 0
            alpha = rng.randrange(len(w)) if test else 0
            c0 = [rng.randrange(1<<n) if test else 0 for _ in range(3)]
            c0.append(c0[0]^c0[1]^c0[2]^image[alpha])
            c1 = [rng.randrange(1<<n) if test else 0 for _ in range(4)]
            outgoing = []
            for lo,hi in zip(c0,c1):
                row = []
                for e in w:
                    low,high = column(e^z)
                    row.append(syndrome(high ^ (lo&low) ^ hi))
                outgoing.append(row)
            accepted = sum((outgoing[0][0]^outgoing[1][u]^outgoing[2][v]^
                            outgoing[3][u^v^alpha])==0
                           for u in range(len(w)) for v in range(len(w)))
            assert (accepted==homogeneous if not test else accepted<=homogeneous)
            total += pairs
        if n==64 and free==list(range(64-h,64)):
            assert homogeneous == next(int(r['numerator']) for r in
                csv.DictReader((Path(__file__).parent/'ranks.csv').open()) if int(r['s'])==64-h)
    if n == 64:
        # Build a small dual example directly from integer second bits.
        s = 4
        basis = [(1<<j)^((1<<j)>>b) for j in range(s,n)]
        second = [column(w)[1] for w in basis]
        polars = [[pre(column(w^z)[1]^second[i]^second[j]) & 15
                   for j,z in enumerate(basis)] for i,w in enumerate(basis)]
        numerator = 0
        for character in range(1<<s):
            matrix = [sum(((y&character).bit_count()%2)<<j for j,y in enumerate(row))
                      for row in polars]
            numerator += 1<<(n-s-rank(matrix))
        expected = next(int(r['numerator']) for r in
            csv.DictReader((Path(__file__).parent/'ranks.csv').open()) if int(r['s'])==s)
        assert numerator == expected
    return total

if __name__=='__main__':
    for n in [*range(12,25),64]:
        print(n,check(n))
