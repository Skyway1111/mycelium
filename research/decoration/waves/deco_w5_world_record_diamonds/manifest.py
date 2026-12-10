import csv
from pathlib import Path
from publish import save
def main():
    sets={}
    for f in sorted(Path('.build').glob('*.[012].in')):
        for line in f.read_text().splitlines():
            w,x,z=map(int,line.split()[:3]);sets[w,x,z]=dict(world=w,scanCX=x,scanCZ=z,verificationBatch=f.stem)
    for pattern in ['depth*.tsv','direct*.tsv','near*.tsv','single.tsv','pilot.tsv']:
        for f in sorted(Path('.build').glob(pattern)):
            with f.open() as stream:
                for r in csv.DictReader(stream,delimiter='\t'):
                    w=int(r['world'])
                    key=w,int(r['cx']),int(r['cz'])
                    if key not in sets:continue
                    v=sets[key]
                    v.update(source=f.stem,decoration=r['decoration'],modeledPure26=r['pure26'],modeledPure6=r['pure6'],modeledMixed26=r['mixed26'])
    for row in sets.values():
        if 'source' not in row:raise ValueError(row)
    save(Path('results/terrain_manifest.tsv'),sorted(sets.values(),key=lambda r:r['world']))
if __name__=='__main__':main()
