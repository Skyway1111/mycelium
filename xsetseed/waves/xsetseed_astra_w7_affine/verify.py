"""Integer certificate for all prefix cuts, and exact finite-width checks."""
import csv
from itertools import product
from math import log2
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCALE = 32
GRID = 64

def transfer(subset, digit):
    g, h = divmod(digit, 2)
    out = [0]*4
    for c,e,x,z in product(range(2), repeat=4):
        if subset & (1 << (2*c+e)):
            v = x ^ z
            label = 2*v + (v^g^h^c^e)
            out[label] |= 1 << (2*((x+g+c)//2) + (z+h+e)//2)
    return out

def stride_check():
    period = (0,1,3,2)
    transitions = [[transfer(s,d) for s in range(16)] for d in range(4)]
    minima = []
    for flip in (0,3):
        for phase in range(4):
            v = [0] + [1]*15
            for j in reversed(range(128)):
                d = period[(j+phase)%4] ^ flip
                v = [sum(v[i] for i in row) for row in transitions[d]]
            minima.append(min(v[1<<i] for i in range(4)))
    assert min(minima)**10 >= 2**(17*128)
    return min(minima)

def rank_bounds():
    known = {0:0, 64:0}
    for row in csv.DictReader((ROOT/'ranks.csv').open()):
        s, taps, num, den = map(int,row.values())
        assert taps == 0xd1b54a32d192ed03
        # floor(32 log2(2**den / num)).
        ceil_log = (num**SCALE-1).bit_length()
        known[s] = den*SCALE - ceil_log
    return [max(0,max(v - SCALE * (k-s if s<k else 2*(s-k))
                      for k,v in known.items())) for s in range(65)]

def check_cuts():
    lower = rank_bounds()
    # Table units 1/(SCALE*GRID) in delta, 1/GRID in p,q.
    D = [lower[j//GRID]*(GRID-j%GRID)+lower[j//GRID+1]*(j%GRID)
         for j in range(58*GRID+1)]
    best, best_p, best_q = 10**12, 0, 0
    for p in range(58*GRID+1):
        for q in range(p+1):
            j = min(4*GRID,q) + max(0,min(30*GRID,q)-max(4*GRID,p-30*GRID))
            d = 64*GRID-p-q
            # Common units 1/(30*SCALE*GRID), gamma=7/10.
            cost = 3*SCALE*(10*p+7*j) + 10*max(0,3*SCALE*d,SCALE*d+D[p]+D[q])
            if cost < best:
                best,best_p,best_q = cost,p,q
    denom = 30*SCALE*GRID
    corrected = best - 2*denom//GRID
    assert corrected * 320 >= 18261 * denom
    print('grid argmin',best_p,best_q,'over',GRID,
          'continuous lower bound on p <= 58:',corrected,'/',denom)

def finite_table():
    print('n  losses (long + short): native, random, selected, carry witness')
    rows = list(csv.DictReader((ROOT/'energy.csv').open()))
    for n in (12,16,20,24,28,64):
        vals = []
        for r in rows:
            if int(r['n']) != n: continue
            vals.append(tuple(3*int(r['d'+k])-log2(int(r['E'+k])) for k in 'LH'))
        assert len(vals)==4
        print(n, ' '.join(f'{a:.3f}+{b:.3f}' for a,b in vals))

if __name__ == '__main__':
    print('minimum exact 128-bit paired language from a single carry state:',stride_check())
    check_cuts()
    finite_table()
