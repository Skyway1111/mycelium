"""Publish measured discovery regions and require a coordinate-identical centered replay."""
import csv,gzip,itertools,sys
from pathlib import Path
from measure import measure,select,select_faces,face_points,save,fields,names
build=Path('.build')
lanes='origin spawn2 border face-top replica-top follow mixedrep amptop ampface spine last0 last1 lastface nearextra facesingle'.split()
paths=[build/(lane+'.blocks') for lane in lanes]
manifest=[]
for lane,path in zip(lanes,paths):
    expected={tuple(map(int,line.split()[:3])) for line in (build/(lane+'.worlds')).read_text().splitlines()}
    observed={tuple(map(int,line.split('\t')[:3])) for line in path.open()}
    if expected!=observed:raise RuntimeError(f'incomplete {lane}: {expected-observed}')
    manifest.extend((lane,*case) for case in sorted(expected))
unique={}
for p in paths:
    with p.open() as raw:
        for key,group in itertools.groupby(raw,key=lambda line:tuple(line.split('\t',3)[:3])):
            lines=list(group)
            if key in unique:
                assert {s.split('\t',4)[4] for s in lines}=={s.split('\t',4)[4] for s in unique[key]},key
            else:unique[key]=lines
canonical=build/'discovery.raw'
with canonical.open('w') as out:
    for group in unique.values():out.writelines(group)
faces=[];worlds=[]
rows,evidence=measure([canonical],faces,worlds);selected=select(rows)
if sys.argv[1]=='centers':
    for r in selected.values():
        lo=[int(v) for v in r['min26'].split(',')];hi=[int(v) for v in r['max26'].split(',')]
        print(r['world'],(lo[0]+hi[0])//32,(lo[2]+hi[2])//32)
    for f in select_faces(faces).values():
        lo=list(map(int,f['lo'].split(',')));hi=list(map(int,f['hi'].split(',')))
        print(f['world'],(lo[0]+hi[0])//32,(lo[2]+hi[2])//32)
    sys.exit()
centerfiles=[build/(s+'.blocks') for s in sys.argv[2:]]
centerfaces=[]
centerrows,centerev=measure(centerfiles,centerfaces)
winners=[];points=[]
def key(r):return tuple(r[f] for f in ('world','scanCX','scanCZ','rank'))
for cat,r in selected.items():
    wanted=evidence[key(r)]
    lo=[int(v) for v in r['min26'].split(',')];hi=[int(v) for v in r['max26'].split(',')]
    cx,cz=(lo[0]+hi[0])//32,(lo[2]+hi[2])//32
    matches=[m for m in centerrows if m['world']==r['world'] and m['scanCX']==cx and m['scanCZ']==cz and centerev[key(m)]==wanted]
    if not matches:raise RuntimeError(f'center replay mismatch {cat} {r["world"]} {cx} {cz}')
    m=matches[0]
    if m['distanceSquared']!=r['distanceSquared']:raise RuntimeError('horizontal spawn mismatch')
    winners.append(dict(category=cat,**m))
    for p,(biome,id,x,z),six in wanted:points.append((cat,r['world'],*p,biome,names[id],x,z,int(six)))
save('results/winners.tsv',winners,['category']+fields)
save('results/verified_components.tsv',rows,fields)
save('results/verified_faces.tsv',faces,list(faces[0]))
save('results/verified_worlds.tsv',worlds,list(worlds[0]))
def table(path,header,rows):
    with open(path,'w') as f:
        wr=csv.writer(f,delimiter='\t',lineterminator='\n');wr.writerow(header);wr.writerows(rows)
facew=[];faceblocks=[]
for cat,f in select_faces(faces).items():
    lo=list(map(int,f['lo'].split(',')));hi=list(map(int,f['hi'].split(',')))
    cx,cz=(lo[0]+hi[0])//32,(lo[2]+hi[2])//32
    wanted=face_points(f,evidence)
    matches=[q for q in centerfaces if (q['world'],q['scanCX'],q['scanCZ'],q['anchor'],q['size'])==
        (f['world'],cx,cz,f['anchor'],f['size']) and face_points(q,centerev)==wanted]
    if not matches:raise RuntimeError(f'face replay mismatch {cat} {f["world"]}')
    facew.append(dict(category=cat,**matches[0]))
    for p,(biome,id,x,z) in wanted:faceblocks.append((cat,f['world'],*p,biome,names[id],x,z))
save('results/face_winners.tsv',facew,list(facew[0]))
table('results/face_winner_blocks.tsv','category world x y z biome feature writerCX writerCZ'.split(),faceblocks)
table('results/terrain_manifest.tsv','lane world cx cz'.split(),manifest)
table('results/winner_blocks.tsv','category world x y z biome feature writerCX writerCZ inLargestFaceSubset'.split(),points)
with gzip.open('results/terrain_blocks.tsv.gz','wt') as f:
    f.write('world\tscanCX\tscanCZ\tspawn\tblock\tbiome\tfeatureIndex\twriterCX\twriterCZ\n')
    with canonical.open() as source:f.writelines(source)
