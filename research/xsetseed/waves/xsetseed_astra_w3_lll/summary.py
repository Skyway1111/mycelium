import json, math
from fractions import Fraction as F
from pathlib import Path
import html
from lattice import certificate, count
from coupling import transfer

root=Path(__file__).resolve().parent
def rows(name):
    return [json.loads(l) for l in (root/name).read_text().splitlines()]
def enclosed(c):
    import itertools
    m=c['modulus']; q=[r[0] for r in c['basis']]
    return sum(all(min(y:=((x*t)%m),(-y)%m)<=r for t,r in zip(q,c['radii'])) for x in range(m))
for k in (1,2,3):
    cert=certificate(12,k)
    assert count(cert)==enclosed(cert)
for d,b in ((2,F(17,4)),(3,F(97,32))):
    tr=transfer(d);states={1}
    while True:
        nxt=states|{t for st in states for t in tr(st)}
        if nxt==states:break
        states=nxt
    def apply(v):
        return {s:sum(w*v[t] for t,w in tr(s).items())/F(4**(d-1)) for s in states}
    f={s:s.bit_count() for s in states};g=apply(f);h=apply(g)
    assert all(h[s]-F(9,2)*g[s]+b*f[s]==0 for s in states)
grid={int(k):(int(probes),F(int(a),int(b))) for k,probes,a,b in map(str.split,(root/'gridcounts.txt').read_text().splitlines())}
native=json.loads((root/'native.json').read_text());totals=[]
for c in native:
    k=c['k']; probes,gfrac=grid[k];leaves=c['expected_leaves'];anchors=c['anchors']
    queries=c['modulus']*probes;hits=(1<<64)*gfrac
    totals.append(dict(k=k,leaf_fraction=str(F(c['passing_residues'],c['modulus'])),anchors=anchors,
        grid_probes=queries,mean_bucket_entries_c0=str(hits),mean_leaf_checks=leaves,
        mean_operations_c0=str(anchors+queries+hits+leaves),
        interval_passing=2**36-3,support_passing=40106721235))
(root/'operations.json').write_text(json.dumps(totals,indent=1)+'\n')
sing=[r for r in rows('slices.jsonl') if r['family']=='singular' and r['cleared']]
couple=rows('coupled_slices.jsonl')
W,H=680,320;l,r,t,b=75,25,30,65
px=lambda k:l+(k-4)*(W-r-l)/6
py=lambda z:t+(0-z)*(H-t-b)/4.2
svg=[f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Native leaf fraction by window width">']
for z in (0,-1,-2,-3,-4):
    y=py(z);svg.append(f'<path d="M{l} {y}H{W-r}" stroke="#ddd"/><text x="{l-10}" y="{y+4}" text-anchor="end">{10**(z+2):g}%</text>')
for k in range(4,11):svg.append(f'<text x="{px(k)}" y="{H-b+22}" text-anchor="middle">{k}</text>')
for pts,color in (([(c['k'],c['passing_residues']/c['modulus']) for c in native],'#4846a7'), ([(r['k'],r['leaves']/2**24) for r in sing],'#087a75'), ([(r['k'],r['leaves']/2**24) for r in couple],'#b35418')):
    xy=[(px(k),py(math.log10(v))) for k,v in pts];points=' '.join(f'{x:.2f},{y:.2f}' for x,y in xy)
    svg.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.5" points="{points}"/>')
    svg.extend(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3" fill="{color}"/>' for x,y in xy)
svg.append(f'<text x="{(W+l-r)/2}" y="{H-10}" text-anchor="middle">Window width k (bits)</text></svg>')
(root/'native.html').write_text('<!doctype html><meta charset="utf-8"><style>body{margin:28px auto;max-width:760px;font:16px system-ui;color:#242731}h2{font-size:22px}svg{font:14px system-ui}p{line-height:1.5}b{margin-right:1em}</style><h2>64-bit graph leaves reaching verification</h2>'+''.join(svg)+'<p><b style="color:#4846a7">Canonical · exact target mean</b><b style="color:#087a75">Cleared · slice</b><b style="color:#b35418">Coupled · slice</b></p><p>The slice contains 2²⁴ graph points on the doubly singular instance. Leaf fractions use a logarithmic scale.</p>')

