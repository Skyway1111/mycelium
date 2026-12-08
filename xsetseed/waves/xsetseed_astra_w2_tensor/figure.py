from pathlib import Path
import json,math
import cairo
native=json.load(open('native_projections.json'))
def mean(w,l,h):return next(q['mean'] for q in native if (q['w'],q['left'],q['right'])==(w,l,h))
hi='0xffffffff00000000';lo='0xffffffff';closed='0xffc0003ff80007ff'
bars=[('Final outputs, high halves',mean(0,hi,hi),'sample'),('Final outputs, low halves',.3982687769457698,'prior sample'),('Before final multiply, high halves',mean(1,hi,hi),'sample'),('Shift-closed upper bound',387216/2**22,'bound'),('Shift-closed image',mean(1,closed,closed),'sample')]
W,H=1000,410;surf=cairo.ImageSurface(cairo.FORMAT_ARGB32,W,H);ctx=cairo.Context(surf);ctx.set_source_rgb(1,1,1);ctx.paint()
def label(x,y,s,size=18,bold=False,col=(.12,.16,.2)):
 ctx.select_font_face('DejaVu Sans',0,1 if bold else 0);ctx.set_font_size(size);ctx.set_source_rgb(*col);ctx.move_to(x,y);ctx.show_text(s)
label(25,41,'Occupied coordinates at 64 bits',26,True)
label(25,69,'Share of all possible values of the selected 64 coordinates',17)
for j,(s,v,k) in enumerate(bars):
 y=108+55*j;label(25,y+15,s,17)
 x=390;scale=780
 ctx.set_source_rgb(.92,.94,.95);ctx.rectangle(x,y,scale*.68,18);ctx.fill()
 ctx.set_source_rgb(*((.73,.43,.14) if k=='bound' else (.12,.45,.49)));ctx.rectangle(x,y,scale*v,18);ctx.fill()
 label(x+scale*v+7,y+15,f'{v:.2%}',17,True)
label(25,389,'All bars except the upper bound are section estimates. The low-half estimate is from Approach 1.',15)
surf.write_to_png('native.png')
body=''.join(f'<div class="item"><span>{s}</span><div class="track"><div class="{k.split()[-1]}" style="width:{100*v/.68:.3f}%"></div></div><b>{v:.2%}</b></div>' for s,v,k in bars)
html='''<!doctype html><meta charset=utf-8><style>body{font-family:var(--font-sans);color:var(--foreground);margin:0}h3{font-size:16px;margin:0 0 12px}.item{display:grid;grid-template-columns:minmax(150px,1fr) minmax(65px,1.3fr) 65px;gap:7px;align-items:center;min-height:32px;font-size:13px}.track{height:10px;background:var(--secondary);border-radius:2px}.track div{height:100%;border-radius:2px}.sample{background:var(--chart-1)}.bound{background:var(--chart-3)}b{text-align:right;font-variant-numeric:tabular-nums}small{display:block;margin-top:8px;color:var(--muted-foreground)}</style><h3>Share of occupied 64-bit projections</h3>'''+body+'<small>Section estimates and one deterministic upper bound. The low-half estimate comes from Approach 1.</small>'
Path('native.html').write_text(html)
