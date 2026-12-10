import csv,subprocess
from pathlib import Path
out={}
for file in ('winners','face_winners'):
    with open('results/'+file+'.tsv') as f:
        for row in csv.DictReader(f,delimiter='\t'):
            w,cx,cz=[row[k] for k in ('world','scanCX','scanCZ')]
            streams={}
            for line in Path(f'.build/audits/{w}_{cx}_{cz}.trace').read_text().splitlines():
                if line.startswith('S '):
                    _,d,i,x,z=line.split();streams[x,z]=d
            for source in row.get('sources26',row.get('sources')).split('|'):
                x,z=source.split('@')[-1].split('=')[0].split(',')
                d=streams[x,z]
                ref=Path('.build/reference')
                if not ref.exists():
                    subprocess.run(['g++','-O2','-fwrapv','../../ref/worldtodecoration.cpp','-o',str(ref)],check=True)
                raw=subprocess.check_output([str(ref),w,x,z],text=True).splitlines()
                assert raw[-1]=='decorationSeed = '+d
                out[int(w),int(x),int(z)]=d
with open('results/writer_seeds.tsv','w') as f:
    print('world','writerCX','writerCZ','decorationSeed',sep='\t',file=f)
    for k,d in sorted(out.items()):print(*k,d,sep='\t',file=f)
