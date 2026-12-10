import json
from pathlib import Path
s=json.loads(Path('summary.json').read_text());w=json.loads(Path('fullwidth.json').read_text())['sections']
rows=[(str(r['n']),r['half']['physical']/2**r['n'],None) for r in s]+[('64',w['mean'],w['CI95'])]
html=['''<!doctype html><html><meta charset="utf-8"><style>
body{font-family:var(--font-sans,system-ui);color:var(--foreground,#222)}h3{margin:4px 0;font-size:17px}p{font-size:12px;margin:0 0 9px;color:var(--muted-foreground,#555)}
.row{display:grid;grid-template-columns:49px 1fr 58px;gap:9px;align-items:center;height:26px;font-size:13px;font-variant-numeric:tabular-nums}.track{height:11px;position:relative;background:var(--secondary,#eee)}.fill{display:block;background:var(--chart-1,#2984a0);height:100%}.range{position:absolute;top:3px;height:5px;background:var(--foreground,#222)}.num{text-align:right}
</style><h3>Reachable pairs at the balanced half cut</h3><p>Share of all possible low-half pairs. The 64-bit bar shows the estimate and its 95% interval.</p>''']
for n,v,ci in rows:
    interval=f'<i class="range" style="left:{100*ci[0]}%;width:{100*(ci[1]-ci[0])}%"></i>' if ci else ''
    html.append(f'<div class="row"><span>{n} bits</span><div class="track"><b class="fill" style="width:{100*v}%"></b>{interval}</div><span class="num">{100*v:.2f}%</span></div>')
Path('coverage.html').write_text('\n'.join(html)+'</html>')

