"""Extend the production palette with shortest distinct directions of its weighted lattice."""
import csv
import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / 'xsetseed_astra_w23_concrete_and_stride'
data = json.loads((OLD/'geometry.json').read_text())
rows = []
for cut in data['cuts']:
    k = cut['k']
    if not 7 <= k <= 10:
        continue
    basis = [[x*w for x,w in zip(v,cut['weights'])] for v in cut['basis']]
    def cross(v,w):
        return [v[(i+1)%3]*w[(i+2)%3] - v[(i+2)%3]*w[(i+1)%3] for i in range(3)]
    dual = [cross(basis[(i+1)%3],basis[(i+2)%3]) for i in range(3)]
    det = abs(sum(a*b for a,b in zip(dual[0],basis[0])))
    prior = cut['axis_palette']
    lim = 8
    while True:
        best = {}
        for coeff in itertools.product(range(-lim,lim+1),repeat=3):
            v = [sum(n*row[i] for n,row in zip(coeff,basis)) for i in range(3)]
            if v[0] <= 0:
                continue
            q = v[0] // cut['weights'][0]
            dist = sum(x*x for x in v)
            best[q] = min(dist,best.get(q,dist))
        extra = sorted((d,q) for q,d in best.items() if q not in prior)
        sphere = extra[511-len(prior)][0]
        if all(sphere*sum(a*a for a in v)<(det*(lim+1))**2 for v in dual):
            break
        lim += 4
    ordered = prior + [q for d,q in extra[:512-len(prior)]]
    assert len(set(ordered)) == 512
    rows.append(' '.join(map(str,[64,k,*ordered])))
(HERE/'palettes.txt').write_text('\n'.join(rows)+'\n')
