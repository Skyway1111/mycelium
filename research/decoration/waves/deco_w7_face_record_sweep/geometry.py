import csv
import gzip
import itertools
import subprocess
import sys
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'deco_w4_mega_diamond_vein'))
from measure import components,face,save

d=7641999375205503142
raw=subprocess.check_output(['.build/score','--dump'],text=True)
points={tuple(row[:3]):row[3] for line in raw.splitlines() for row in [list(map(int,line.split()))]}
core=max(components(points,face),key=len)
w6=Path('../deco_w6_super_template_hunt/results')
with gzip.open(w6/'winner_blocks.tsv.gz','rt') as f:
    vanilla={(int(r['x'])-16*int(r['writerX']),int(r['y']),int(r['z'])-16*int(r['writerZ'])):int(r['featureId'])
             for r in csv.DictReader(f,delimiter='\t') if r['category']=='pure_faces_one_writer'}
assert len(core)==55 and {p:points[p] for p in core}==vanilla
rows=[dict(x=x,y=y,z=z,feature=points[x,y,z]) for x,y,z in sorted(core)]
save('results/core.tsv',rows,rows[0].keys())
geometry=[]
body=set(core)
for dx,dz in itertools.product((-1,0,1),repeat=2):
    def gap(p):return max(16*dx-p[0],0,p[0]-(16*dx+15))+max(16*dz-p[2],0,p[2]-(16*dz+15))
    local=[p for p in core if gap(p)==0]
    crossing=sum(1 for x,y,z in local for ox,oy,oz in face if (x+ox,y+oy,z+oz) in body and gap((x+ox,y+oy,z+oz)))
    geometry.append(dict(dx=dx,dz=dz,occupied=len(local),minTaxicabToChunk=min(map(gap,core)),
                         outwardCoreFaces=sum(gap(p)==1 for p in core),coreBondsAcrossBoundary=crossing))
save('results/geometry.tsv',geometry,geometry[0].keys())
with (w6/'templates.tsv').open() as f:
    peers=[r for r in csv.DictReader(f,delimiter='\t') if int(r['decoration'])%16==d%16 and int(r['best6'])>=50 and r['anchorRegion'] in ('SW','SE','NW','NE')]
save('results/peers.tsv',peers,peers[0].keys())
print(hex(d),d&15,Counter(points[p] for p in core))
