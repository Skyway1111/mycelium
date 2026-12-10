"""Reproducible folded matrices. Integer bit i is coordinate i in its branch."""
from pathlib import Path
import json
import random

ROOT = Path(__file__).resolve().parent
K1 = 0xbf58476d1ce4e5b9
K2 = 0x94d049bb133111eb
G = 0x9e3779b97f4a7c15
KS = (1, 2, 4, 6, 8, 10)
REPORT_K = (1, 2, 4, 8, 10, 12, 16)

def basis(words):
    piv = {}
    for x in words:
        while x:
            i = x.bit_length()-1
            if i not in piv:
                piv[i] = x
                break
            x ^= piv[i]
    return piv

def short(rows, allowed):
    piv, out = {}, []
    for word in rows:
        v = word & ~allowed
        while v:
            i = v.bit_length()-1
            if i not in piv:
                piv[i] = (v,word)
                break
            d,r = piv[i]
            v ^= d
            word ^= r
        if not v: out.append(word)
    return out

def systematic(rows, n, side):
    rows = rows[:]
    for i in range(n):
        bit = i + n*side
        j = next(j for j in range(i,n) if rows[j]>>bit & 1)
        rows[i], rows[j] = rows[j], rows[i]
        for j in range(n):
            if i != j and rows[j]>>bit & 1: rows[j] ^= rows[i]
    return rows

def parameters(n):
    return (1<<n)-1, (30*n+32)//64, (27*n+32)//64

def pair(u,n):
    m,a,b = parameters(n)
    def branch(x):
        y = ((x^(x>>a))*K1)&m
        return ((y^(y>>b))*K2)&m
    return branch(u) | (branch((u+G)&m)<<n)

def synd(z,rows):
    return sum(((z&r).bit_count()%2)<<i for i,r in enumerate(rows))

def make(n):
    rng = random.Random(4938971+100*n)
    halves = []
    for _ in range(2):
        while True:
            h = [rng.getrandbits(n) for _ in range(n)]
            if len(basis(h))==n:
                halves.append(h)
                break
    return [x|(y<<n) for x,y in zip(*halves)], rng.getrandbits(n)

if __name__=='__main__':
    for n in (12,16,20,24,64):
        rows,u = make(n)
        (ROOT/f'input{n}.json').write_text(json.dumps(dict(n=n,rows=list(map(hex,rows)),planted=hex(u)),indent=2)+'\n')
        with (ROOT/f'matrix{n}.txt').open('w') as f:
            for side in range(2):
                for w in systematic(rows,n,side):
                    print(hex((w>>(n*(1-side)))&((1<<n)-1))[2:],file=f)
