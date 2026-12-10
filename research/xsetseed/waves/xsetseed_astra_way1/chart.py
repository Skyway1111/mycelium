import json,math
from pathlib import Path
r=json.load(open('summary.json'))['solvers']
def figure(theme):
    fg='var(--foreground)' if theme else '#18232c'
    grid='var(--border)' if theme else '#d7dde0'
    scan='var(--muted-foreground)' if theme else '#687681'
    phy='var(--chart-1)' if theme else '#095b69'
    def x(n):return 68+(n-12)*24
    def y(v):return 208-(v-8)*6.95
    parts=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 620 266" width="620" height="266" role="img" aria-label="Median base-two log candidate counts at widths 12 to 32. Physical lifting reaches 25.94 at width 32, versus 32 for exhaustive search.">',
           '<g font-family="system-ui, sans-serif" font-size="13" fill="'+fg+'">',
           '<text x="20" y="20">Candidate counts, log₂</text>']
    for v in (8,12,16,20,24,28,32):
        parts.append(f'<line x1="68" x2="548" y1="{y(v)}" y2="{y(v)}" stroke="{grid}"/><text x="55" y="{y(v)+4}" text-anchor="end">{v}</text>')
    for n in (12,16,20,24,28,32):
        parts.append(f'<text x="{x(n)}" y="229" text-anchor="middle">{n}</text>')
    parts.append('<text x="308" y="256" text-anchor="middle">Word width in bits</text>')
    for key,col,dash in [('scan',scan,'6 4'),('physical',phy,'none')]:
        data=r[key]['medians'];pts=[(x(z['n']),y(math.log2(z['leaves']))) for z in data if z['n']<=32]
        points=' '.join(f'{a},{b:.2f}' for a,b in pts)
        parts.append(f'<polyline points="{points}" fill="none" stroke="{col}" stroke-width="2.8" stroke-dasharray="{dash}"/>')
        for a,b in pts:parts.append(f'<circle cx="{a}" cy="{b:.2f}" r="3.4" fill="{col}"/>')
        label='Scan' if key=='scan' else 'Lifting'
        parts.append(f'<text x="557" y="{pts[-1][1]+4:.2f}" fill="{col}">{label}</text>')
    return ''.join(parts)+'</g></svg>'
Path('scaling.svg').write_text(figure(False))
Path('scaling.html').write_text('<!doctype html><html><style>body{margin:0}svg{display:block;width:100%;height:266px}</style>'+figure(True)+'</html>')

