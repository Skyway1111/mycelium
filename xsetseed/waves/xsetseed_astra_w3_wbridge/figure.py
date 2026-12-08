import json,math
from pathlib import Path
p=json.load(open('confidence.json'));m=json.load(open('multiplicity.json'))
b=sum(r['words'] for r in json.load(open('linear.json')) if r['n']==64 and r['left']==r['right']==32)
a=min(r['words'] for r in json.load(open('prefix_all.json')) if r['n']==64 and r['d']==0)
rows=[('Coordinate mask, guaranteed',64-math.log2(m['upper'])),('Coordinate mask, section estimate',-math.log2(p['fraction'])),('Linear projection, 32 + 32',64-math.log2(b)),('Linear projection, 18 + 46',64-math.log2(a))]
colors=['#56778a','#7997a8','#357765','#155647']
labels=''.join(f'<text x="12" y="{34+i*43}" fill="#243c40">{lab}</text><rect x="279" y="{21+i*43}" width="{val*23:.2f}" height="16" rx="2" fill="{color}"/><text x="{286+val*23:.2f}" y="{35+i*43}" fill="#243c40">{val:.2f}</text>' for i,((lab,val),color) in enumerate(zip(rows,colors)))
svg=f'<svg xmlns="http://www.w3.org/2000/svg" width="690" height="194" viewBox="0 0 690 194" style="font:15px sans-serif"><rect width="690" height="194" fill="#fff"/>{labels}<text x="280" y="189" fill="#486165" font-size="13">Bits saved relative to 2⁶⁴ projected words</text></svg>'
Path('compression.svg').write_text(svg)
body=''.join(f'<div class="row"><span>{lab}</span><div class="meter"><i style="width:{val/14*100:.3f}%;background:var(--chart-{1 if i<2 else 2})"></i></div><b>{val:.2f}</b></div>' for i,(lab,val) in enumerate(rows))
Path('compression.html').write_text('''<!doctype html><meta charset="utf-8"><style>
:root{font-family:var(--font-sans,system-ui);color:var(--foreground)}
p{margin:2px 0 12px;font-weight:600}.row{display:grid;grid-template-columns:minmax(150px,2fr) minmax(90px,3fr) 38px;gap:8px;align-items:center;min-height:35px;font-size:13px}
.meter{height:13px;background:var(--secondary);border-radius:2px;overflow:hidden}.meter i{display:block;height:100%}b{font-variant-numeric:tabular-nums;text-align:right}</style>
<p>Bits saved relative to 2⁶⁴ projected words</p>'''+body)
