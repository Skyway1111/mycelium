import json
from pathlib import Path
counts=list(map(int,json.loads(Path('laws.json').read_text())['midpoint_deficiency_counts']))
total=sum(counts)
bars=[]
for label,v in zip(['2⁶⁴','2⁶³','2⁶²','2⁶¹','≤ 2⁶⁰'],counts[:4]+[sum(counts[4:])]):
    p=100*v/total
    bars.append(f'<div class="row"><span>{label}</span><div class="track"><div class="bar" style="width:{2*p:.6f}%"></div></div><span class="num">{p:.2f}%</span></div>')
html='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Midpoint state counts</title>
<style>
body{margin:0;color:var(--foreground,CanvasText);font:15px var(--font-sans,system-ui)}
figure{margin:0;padding:0}figcaption{font-size:16px;font-weight:600;margin-bottom:4px}
p{margin:0 0 14px;color:var(--muted-foreground,GrayText);font-size:13px}
.row,.axis{display:grid;grid-template-columns:58px 1fr 60px;align-items:center;gap:8px}
.row{height:32px;font-variant-numeric:tabular-nums}.track{border-left:1px solid var(--border,GrayText);height:21px}
.bar{background:var(--chart-1,#49779a);height:100%;border-radius:0 3px 3px 0}.num{text-align:right}
.axis{margin-top:3px}.ticks{display:flex;justify-content:space-between;font-size:11px;color:var(--muted-foreground,GrayText)}
</style><figure><figcaption>Live states at a balanced midpoint</figcaption><p>Exact probability for a uniform invertible 64 × 64 binary matrix</p>'''+''.join(bars)+'''<div class="axis"><span></span><div class="ticks"><span>0%</span><span>25%</span><span>50%</span></div></div></figure></html>'''
Path('midpoint_law.html').write_text(html+'\n')
