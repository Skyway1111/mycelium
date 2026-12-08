"""Exact primal bases, shortest vectors, and exhaustive fixed-leaf gadget checks."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from math import floor
import sys, json
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'xsetseed_astra_w3_lll'))
from lattice import lll, det

K = 0xbf58476d1ce4e5b9

def inverse(a):
    n = len(a)
    rows = [[F(v) for v in row] + [F(j == i) for j in range(n)] for i, row in enumerate(a)]
    for j in range(n):
        idx = next(i for i in range(j,n) if rows[i][j])
        rows[j], rows[idx] = rows[idx], rows[j]
        rows[j] = [x / rows[j][j] for x in rows[j]]
        for i in range(n):
            if i != j:
                rows[i] = [x - rows[i][j]*y for x,y in zip(rows[i], rows[j])]
    return [row[n:] for row in rows]

def geometry(n,k,I):
    a,b = (30*n+32)//64,(27*n+32)//64
    m = 1 << (n-k)
    s = [max(0,n-k-i*b) for i in (1,2)]
    w = [2*((1 << (n-a))-1)] + [(1 << (n-i*b-t))-1 for i,t in zip((1,2),s)]
    c = [I*(1 << t) % m for t in s]
    inputs = [[1,*c],[0,m,0],[0,0,m]]
    dual = [[v//d for v,d in zip(row,w)] for row in lll([[v*d for v,d in zip(row,w)] for row in inputs])]
    pinv = inverse(dual)
    assert all((x*m).denominator == 1 for row in pinv for x in row)
    primal = [[int(x*m) for x in row] for row in pinv]
    assert abs(det(primal)) == m
    scaled = [[F(x,d) for x,d in zip(col,w)] for col in zip(*primal)]
    # Reduce the primal as well so the exact coefficient search has constant size.
    red = lll(scaled)
    radius = min(max(map(abs,row)) for row in red)
    ri = inverse(red)
    bounds = [floor(radius*sum(abs(ri[i][j]) for i in range(3))) for j in range(3)]
    ell = min(max(abs(sum(row[i]*t for row,t in zip(red,z))) for i in range(3))
              for z in product(*(range(-h,h+1) for h in bounds)) if any(z))
    return dual,primal,w,ell

def main():
    native = {r['n']:r for r in map(json.loads,(ROOT.parent/'xsetseed_astra_w5_omegak/finite_lines.jsonl').read_text().splitlines())}
    examples = list(map(json.loads,(ROOT.parent/'xsetseed_astra_w5_omegak/growing.jsonl').read_text().splitlines()))
    inverse5 = {r['n']:r['I_mod_B2'] for r in examples} | {n:r['I'] for n,r in native.items()}
    with (ROOT/'basis.txt').open('w') as f, (ROOT/'geometry.jsonl').open('w') as out:
        for n in [*range(12,25),64,96,128,160,192,224]:
            a,b = (30*n+32)//64,(27*n+32)//64
            cuts={max(1,a//4),min(n-2*b,max(2,(a+2)//3))}
            if n<=64: cuts.add(n-2*b+1)
            for k in sorted(cuts):
                for family,I in [('native',pow(K,-1,1<<n)),('denominator',inverse5.get(n))]:
                    if I is None: continue
                    dual,p,w,ell = geometry(n,k,I)
                    print(json.dumps(dict(n=n,k=k,family=family,ell=str(ell),inverse=I)),file=out)
                    if n<=64:
                        word = K % (1<<n) if family=='native' else (1<<(n-1)) | pow(I,-1,1<<(2*b))
                        print(n,k,family,word,*[v for mat in (dual,p) for row in mat for v in row],file=f)
    for d in range(1,7):
        m = 2 << d
        for x,y in product(range(m//2),repeat=2):
            mask=m-1
            leaves=sum((x+(z^x))&mask == ((z^y)-y)&mask for z in range(m))
            assert leaves == (0 if x&y else m >> (x|y).bit_count())
    print('Exact bases, shortest-vector searches and disjointness audits passed.')
if __name__=='__main__': main()
