import csv
import gzip
import itertools
from pathlib import Path
import shutil
import sys
from measure_replays import save,run

def publish(stems):
    rows={};regions={}
    for stem in stems:
        path=Path('results')/(stem+'.tsv')
        for row in csv.DictReader(path.open(),delimiter='\t'):
            key=tuple(row[x] for x in ('world','cx','cz'))
            if key in rows and row!=rows[key]:raise ValueError(key)
            rows[key]=row
        file=Path('.build')/(stem+'.blocks')
        for key,group in itertools.groupby(file.read_bytes().splitlines(keepends=True),key=lambda line:tuple(s.decode() for s in line.split(b'\t',3)[:3])):
            block=b''.join(group)
            if key in regions and regions[key]!=block:raise ValueError(f'Inconsistent duplicate region {key}')
            regions[key]=block
    assert rows.keys()==regions.keys()
    manifest=Path('results/terrain_manifest.tsv')
    save(manifest,list(rows.values()))
    with open('.build/terrain_manifest.blocks','wb') as f:
        for key in rows:f.write(regions[key])
    with open('.build/terrain_manifest.blocks','rb') as src,gzip.open('results/terrain_blocks.tsv.gz','wb') as dst:shutil.copyfileobj(src,dst)
    run([manifest])

if __name__=='__main__':publish(sys.argv[1:])
