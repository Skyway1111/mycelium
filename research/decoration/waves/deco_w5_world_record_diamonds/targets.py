import csv
from pathlib import Path
files=sorted(Path('.build').glob('corner[0-9].full.tsv')) or sorted(Path('.build').glob('corner[0-9].tsv'))
rows=[r for f in files for r in csv.DictReader(f.open(),delimiter='\t') if (int(r['minX'])<=2 and int(r['minZ'])<=2) or (int(r['pure6'])>=44 and min(int(r['minX']),int(r['minZ']))<=2)]
rows.sort(key=lambda r:(-int(r['pure26']),-int(r['pure6']),int(r['decoration'])))
fields='decoration pure26 pure6 minX minY minZ maxX maxY maxZ'.split()
dest=Path('results/targets.txt.tmp')
dest.write_text(Path('results/primary.txt').read_text()+''.join(' '.join(r[k] for k in fields)+'\n' for r in rows[:511]))
dest.replace('results/targets.txt')
