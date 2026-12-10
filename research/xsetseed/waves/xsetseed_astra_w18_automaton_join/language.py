"""Exact projected arithmetic-difference support, with the physical limb seams."""
from collections import Counter, defaultdict
from functools import cache
from itertools import product
from random import Random


def shifts(n):
    return (30*n+32)//64, (27*n+32)//64


def alternating(n):
    return sum(1 << i for i in range(0, n, 2))


def pack(c0, c1, c2, b0, b1):
    return c0 | c1 << 1 | c2 << 2 | b0 << 3 | b1 << 4


@cache
def edges(g0, g1, g2, obs):
    """g2 = -1 after the third limb ends. obs selects low/middle output bits."""
    labels = [set() for _ in range(4)]
    for s in range(32):
        c0,c1,c2,b0,b1 = [(s >> i) & 1 for i in range(5)]
        for x,y,z in product(range(2), range(2), range(2 if g2 >= 0 else 1)):
            X, Y = x + g0 + c0, y + g1 + c1
            Z = z + g2 + c2 if g2 >= 0 else 0
            low = ((X ^ Y) & 1) - (x ^ y) - b0
            mid = ((Y ^ Z) & 1) - (y ^ z) - b1 if g2 >= 0 else 0
            dest = pack(X//2,Y//2,Z//2, int(low < 0),int(mid < 0))
            labels[((low & 1) | ((mid & 1) << 1)) & obs].add((s, dest))
    # Reverse adjacency. A bit-parallel operation transposes every boundary row
    # at once: states with the same displacement share one mask and shift.
    result = []
    for label in range(4):
        if label & ~obs:
            continue
        masks = defaultdict(int)
        for s, dest in labels[label]:
            masks[dest-s] |= 1 << s
        result.append(tuple(masks.items()))
    return tuple(result)


ROWS = sum(1 << (32*j) for j in range(8))
START = 0
FINAL = 0
for j in range(8):
    mid, top, borrow = [(j >> i) & 1 for i in range(3)]
    START |= 1 << (32*j + pack(0,mid,top,0,borrow))
    for c2,b1 in product(range(2), repeat=2):
        FINAL |= 1 << (32*j + pack(mid,top,c2,borrow,b1))


@cache
def full_trans(g0,g1,g2,obs):
    return tuple(tuple((diff, mask*ROWS) for diff,mask in masks)
                 for masks in edges(g0,g1,g2,obs))


def advance(state, table):
    result = 0
    for diff, mask in table:
        if diff > 0:
            result |= (state & mask) << diff
        else:
            result |= (state & mask) >> -diff
    return result


def columns(n, stride, h, r):
    a,_ = shifts(n)
    for i in range(a):
        g2 = (stride >> (2*a+i)) & 1 if 2*a+i<n else -1
        obs = int(h <= i < r) | (int(h <= a+i < r) << 1)
        yield (stride >> i) & 1, (stride >> (a+i)) & 1, g2, obs


def support(n, stride, h=0, r=None, details=False):
    a,_ = shifts(n)
    if r is None:
        r=n-a
    assert 0 <= h <= r <= n-a and 2*a <= n <= 3*a
    pop={START:1}
    peak=0
    for digits in columns(n,stride,h,r):
        nxt=Counter()
        tables=full_trans(*digits)
        for s,count in pop.items():
            for table in tables:
                dest=advance(s,table)
                if dest:
                    nxt[dest]+=count
        pop=nxt
        peak=max(peak,len(pop))
    total=sum(count for s,count in pop.items() if s & FINAL)
    return (total,peak) if details else total


def minimal_widths(n,stride,h=0,r=None):
    """Myhill--Nerode class counts at each column boundary, including reachable dead states."""
    if r is None:r=n-shifts(n)[0]
    reached={START}
    layers=[]
    for digits in columns(n,stride,h,r):
        tables=full_trans(*digits)
        layer={v:tuple(advance(v,t) for t in tables) for v in reached}
        layers.append(layer)
        reached={u for row in layer.values() for u in row}
    classes={v:int(bool(v&FINAL)) for v in reached}
    widths=[len(set(classes.values()))]
    for layer in reversed(layers):
        ids={}
        prev={}
        for v,row in layer.items():
            sig=tuple(classes[u] for u in row)
            prev[v]=ids.setdefault(sig,len(ids))
        classes=prev; widths.append(len(ids))
    return widths[::-1]

def direct(n,g):
    a,_=shifts(n)
    mask=(1<<n)-1
    low=(1<<(n-a))-1
    return {(((v := (u+g) & mask) ^ (v >> a)) - (u ^ (u >> a))) & low for u in range(1 << n)}


if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('n',type=int)
    ap.add_argument('g',type=lambda s:int(s,0),nargs='?')
    args=ap.parse_args()
    print(support(args.n,alternating(args.n) if args.g is None else args.g,details=True))
