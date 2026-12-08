"""First translated physical swap tile of Wave 8A at each native cut."""
from collections import Counter
from pathlib import Path
from random import Random
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "xsetseed_astra_w7_primal"))
from geometry import geometry

order = 1 << 64
inv1 = pow(0xbf58476d1ce4e5b9, -1, order)
inv2 = pow(0x94d049bb133111eb, -1, order)
stride = 0x9e3779b97f4a7c15
for k in (9,10,11):
    rng = Random(10391+k)
    span = [0]
    for i in range(k):
        v = (rng.getrandbits(64-2*k) << k) | (1 << i)
        span += [z ^ v for z in span]
    m = 1 << (64-k)
    axes, _, weights, _ = geometry(64,k,inv1)
    radii = [sum(abs(x)*w for x,w in zip(row,weights)) for row in axes]
    h = min(k,10)
    clear = (m-1) & ~(((1 << k)-1) << (37-k)) & ~(((1 << h)-1) << max(0,10-k))
    def cell(x, side):
        w = x*inv2 % m
        y = (w ^ (w >> 27) ^ (w >> 54)) & clear
        z = y*inv1-side*stride
        return tuple((a[0]*z % m)//max(1,r) for a,r in zip(axes,radii))
    rows, counts = [], []
    for side in (0,1):
        base = rng.getrandbits(64)
        entries = [(base^v,cell(base^v,side)) for v in span]
        rows.append(entries)
        counts.append(Counter(c for _,c in entries))
    a,b = counts
    selected = max(a.keys() & b.keys(), key=lambda c:(a[c]*b[c],c))
    print(k)
    for side in rows:
        for x,c in side:
            print(x,int(c == selected))
