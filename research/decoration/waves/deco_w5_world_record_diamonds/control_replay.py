from pathlib import Path
import subprocess
import measure
from publish import save,signature
files=[Path('.build/baseline.blocks'),Path('.build/secondary-control.blocks')]
rows,blocks=measure.measure(files)
controls=[r for r in rows if r['rank']==1]
centers=[]
for r in controls:
    lo,hi=[tuple(map(int,r[f].split(','))) for f in ('min26','max26')]
    centers.append((r['world'],(lo[0]+hi[0])//32,(lo[2]+hi[2])//32))
dump=Path('.build/reference-centered.blocks')
with dump.open('w') as out:
    subprocess.run(['./game.sh','TerrainProbe'],input=''.join(' '.join(map(str,c))+'\n' for c in centers),text=True,stdout=out,check=True)
replay,observed=measure.measure([dump])
for r in controls:
    actual=next(s for s in replay if s['world']==r['world'] and s['rank']==1)
    assert signature(blocks,r)==signature(observed,actual)
save(Path('results/reference_origin_worlds.tsv'),controls)
print('Both supplied world-at-origin controls reproduced in fresh centered terrain.')
