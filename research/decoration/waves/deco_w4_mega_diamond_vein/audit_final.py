import csv,gzip,hashlib,re,subprocess
from pathlib import Path
build=Path('.build')
def run(cmd,path=None):
    data=path.read_bytes() if path is not None else None
    r=subprocess.run(cmd,input=data,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,check=True)
    return r.stdout.decode()
cases=[(-3434411227861452784,0,0,build/'audit.trace')]
for p in sorted((build/'audits').glob('*.trace')):
    w,x,z=map(int,p.stem.split('_'));cases.append((w,x,z,p))
with gzip.open('results/oracle_traces.txt.gz','wt') as archive,open('results/audits.tsv','w') as output:
    wr=csv.writer(output,delimiter='\t',lineterminator='\n')
    wr.writerow(('world','cx','cz','invocations','rawDraws','oreVoxelVisits','diamondWrites','JavaSeedAndDraws','nativeGeometryAndDraws','gpuDraws','traceSHA256'))
    for w,x,z,p in cases:
        native=run(['.build/oracle'],p)
        n,d,v,writes=map(int,re.search(r'Matched (\d+) placed features, (\d+) draws, (\d+) ore voxel visits, (\d+) diamond writes',native).groups())
        assert f'matched {d} live draws' in run(['./game.sh','Oracle',str(p),str(w)])
        assert f'matched {d} live draws' in run(['.build/diamond_miner','audit',str(p)])
        wr.writerow((w,x,z,n,d,v,writes,'pass','pass','pass',hashlib.sha256(p.read_bytes()).hexdigest()))
        archive.write(f'WORLD {w} {x} {z}\n'+p.read_text())
