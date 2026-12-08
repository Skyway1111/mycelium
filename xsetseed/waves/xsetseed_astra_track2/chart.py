import json,math
from pathlib import Path
root=Path(__file__).resolve().parent
rows=[json.loads(x) for x in (root/'xor_solver.jsonl').read_text().splitlines()][:6]
x=lambda n:66+27*(n-12)
y=lambda t:202-31*(math.log10(t)+5)
svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 700 260" role="img" aria-label="Structured XOR observation, complete recovery time by width on a logarithmic scale"><g font-family="system-ui,sans-serif" font-size="13" fill="#65758a">']
for e,label in [(-5,'10 µs'),(-4,'100 µs'),(-3,'1 ms'),(-2,'10 ms'),(-1,'100 ms'),(0,'1 s'),(1,'10 s')]:
 yy=y(10**e);svg.append(f'<path d="M 65 {yy} H 620" stroke="#a5b1c0" opacity=".32"/><text x="58" y="{yy+4}" text-anchor="end">{label}</text>')
for row in rows:
 xx=x(row['n']);svg.append(f'<text x="{xx}" y="229" text-anchor="middle">{row["n"]}</text>')
svg.append('<text x="338" y="252" text-anchor="middle">Word width (bits)</text>')
for name,color,vals in [('Exhaustive','#ac583d',[r['brute_s'] for r in rows]),('Carry solver','#217d85',[r['setup_s']+r['query_s'] for r in rows])]:
 pts=[(x(r['n']),y(v)) for r,v in zip(rows,vals)]
 svg.append('<polyline fill="none" stroke="'+color+'" stroke-width="2.6" points="'+' '.join(f'{a},{b:.2f}' for a,b in pts)+'"/>')
 for a,b in pts:svg.append(f'<circle cx="{a}" cy="{b:.2f}" r="3" fill="{color}"/>')
 svg.append(f'<text x="616" y="{pts[-1][1]+4:.2f}" fill="{color}">{name}</text>')
svg.append('</g></svg>')
plot=''.join(svg);(root/'scaling.svg').write_text(plot)
(root/'scaling.html').write_text('<!doctype html><meta charset="utf-8"><style>figure{margin:0}h3{font:600 16px var(--font-sans,system-ui);color:var(--foreground)}svg{width:100%;height:260px}figcaption{color:var(--muted-foreground);font:13px var(--font-sans,system-ui)}</style><figure><h3>Finding every seed for a known output XOR of 1</h3>'+plot+'<figcaption>Single CPU thread. Carry-solver times include index construction. Exhaustive search independently verified every result.</figcaption></figure>')
