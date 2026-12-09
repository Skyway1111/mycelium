import argparse
import csv
import gzip
import hashlib
from pathlib import Path
import measure

BUILD = Path('.build')
RESULTS = Path('results')
ARCHIVE = Path('/home/Matthew/Downloads/diaveins2-results.txt')
CONTROLS = {-6891848762888992262, 1403213307165593138}

def save(path, rows):
    if not rows:
        raise ValueError(f'No rows for {path}')
    measure.save(path,rows,rows[0].keys())

def load_runs(paths):
    faces, worlds = [], []
    rows, blocks = measure.measure(paths, faces, worlds)
    return rows, blocks, faces, worlds

def membership(worlds):
    known={w%(1<<64):w for w in worlds}
    present=set()
    lines=0
    h=hashlib.sha256()
    with ARCHIVE.open('rb') as f:
        for line in f:
            h.update(line)
            seed=int(line.split(None,1)[0])%(1<<64)
            if seed in known:present.add(known[seed])
            lines+=1
    return present,lines,h.hexdigest()

def key(r):
    return r['world'],r['scanCX'],r['scanCZ'],r['rank']

def select(rows,faces,blocks,allowed):
    selections={}
    rows=[r for r in rows if r['world'] in allowed]
    parents={key(r):r for r in rows}
    def choose(label,pred):
        choices=[r for r in rows if pred(r)]
        if choices:
            def rank(r):
                fossils=0
                if label=='ore_fossil26':
                    fossils=int(next(s.split('=')[1] for s in r['features26'].split('|') if s.startswith('fossil_lower=')))
                return r['size26'],fossils,r['size6'],-r['distanceSquared'],-r['world']
            r=max(choices,key=rank)
            selections[label]=(r,None)
    def pure(r):return 'fossil_lower' not in r['features26']
    choose('pure26',pure)
    choose('ore_fossil26',lambda r:'fossil_lower' in r['features26'] and 'ore_diamond' in r['features26'])
    choose('near_spawn_16',lambda r:pure(r) and r['distanceSquared']<=16**2)
    choose('near_spawn_1024',lambda r:pure(r) and r['distanceSquared']<=1024**2)
    choose('near_spawn_2048',lambda r:pure(r) and r['distanceSquared']<=2048**2)
    choose('single_writer',lambda r:pure(r) and r['writers26']==1)
    choose('single_occupied_and_writer',lambda r:pure(r) and r['writers26']==1 and r['chunks26']==1)
    face=max((f for f in faces if f['world'] in allowed and 'fossil_lower' not in f['features']),
             key=lambda f:(f['size'],f['parentSize26'],-f['distance'],-f['world']))
    selections['pure6']=(parents[face['world'],face['scanCX'],face['scanCZ'],face['parentRank']],face)
    return selections

def center(r,face):
    lo,hi=[tuple(map(int,s.split(','))) for s in ((face['lo'],face['hi']) if face else (r['min26'],r['max26']))]
    return r['world'],(lo[0]+hi[0])//32,(lo[2]+hi[2])//32

def signature(evidence,row):
    return tuple((p,data) for p,data,_ in evidence[key(row)])

def gzcat(path,files):
    with path.open('wb') as raw,gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0) as gz:
        for f in files:gz.write(Path(f).read_bytes())

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['prepare','verify'])
    a=parser.parse_args()
    files=sorted(BUILD.glob('*.[012].blocks'))
    rows,evidence,faces,regions=load_runs(files)
    world_ids={r['world'] for r in regions}
    duplicate,n,sha=membership(world_ids)
    novelty=[dict(world=w,inInputArchive=int(w in duplicate),suppliedControl=int(w in CONTROLS)) for w in sorted(world_ids)]
    save(RESULTS/'novelty.tsv',novelty)
    winners=select(rows,faces,evidence,world_ids-duplicate-CONTROLS)
    centers=list(dict.fromkeys(center(r,f) for r,f in winners.values()))
    save(RESULTS/'verified_regions.tsv',regions)
    save(RESULTS/'verified_components.tsv',rows)
    (RESULTS/'archive-check.log').write_text(f'input={ARCHIVE}\nrows={n}\nsha256={sha}\nverifiedWorlds={len(world_ids)}\narchiveMatches={len(duplicate)}\n')
    if a.mode=='prepare':
        (BUILD/'traces').mkdir(exist_ok=True)
        (BUILD/'centered.in').write_text(''.join(f'{w} {x} {z} .build/traces/{w}_{x}_{z}\n' for w,x,z in centers))
        for label,(r,f) in winners.items():
            print(label,r['world'],r['size26'],f['size'] if f else r['size6'],f['anchor'] if f else r['anchor26'])
        return
    replay,revidence,rfaces,_=load_runs([BUILD/'centered.blocks'])
    measurements=[];points=[];ore_names=measure.names
    for label,(r,f) in winners.items():
        w,cx,cz=center(r,f)
        verified=next((s for s in replay if (s['world'],s['scanCX'],s['scanCZ'])==(w,cx,cz) and signature(evidence,r)==signature(revidence,s)),None)
        if not verified:raise RuntimeError(f'Centered component differs in {label}, {w}')
        for field in measure.fields:
            if field not in ('scanCX','scanCZ','rank') and r[field]!=verified[field]:
                raise RuntimeError(f'{label} centered {field} differs')
        subset={p for p,_,isface in evidence[key(r)] if isface}
        if f:
            subset={p for p,_ in measure.face_points(f,evidence)}
            match=next((rf for rf in rfaces if (rf['world'],rf['scanCX'],rf['scanCZ'],rf['parentRank'],rf['anchor'])==(w,cx,cz,verified['rank'],f['anchor'])),None)
            if not match or set(measure.face_points(match,revidence))!=set(measure.face_points(f,evidence)):
                raise RuntimeError(f'Centered face differs in {w}')
        anchor=f['anchor'] if f else r['anchor26']; feature=r['features26']
        output=dict(category=label,world=w,size26=r['size26'],size6=len(subset),teleport='/tp @s '+anchor.replace(',',' '),
                    occupied26=r['chunks26'],writers26=r['writers26'],occupied6=f['chunks'] if f else r['chunks6'],
                    writers6=f['writers'] if f else r['writers6'],biome=f['biome'] if f else r['biome'],
                    spawn=r['spawn'],distanceSquared=f['distance'] if f else r['distanceSquared'],
                    min26=r['min26'],max26=r['max26'],features26=feature,features6=f['features'] if f else r['features6'],
                    sources26=r['sources26'],sources6=f['sources'] if f else r['sources6'],replayCX=cx,replayCZ=cz)
        measurements.append(output)
        for p,(biome,id,x,z),_ in evidence[key(r)]:
            points.append(dict(category=label,world=w,x=p[0],y=p[1],z=p[2],biome=biome,feature=ore_names[id],writerCX=x,writerCZ=z,inFace=int(p in subset)))
    save(RESULTS/'winners.tsv',measurements);save(RESULTS/'winner_blocks.tsv',points)
    gzcat(RESULTS/'terrain_blocks.tsv.gz',files);gzcat(RESULTS/'centered_blocks.tsv.gz',[BUILD/'centered.blocks'])
    fossils=[]
    for w,x,z in centers:
        f=BUILD/'traces'/f'{w}_{x}_{z}.fossils'
        for line in f.read_text().splitlines():
            world,cx,cz,pos,biome,rotation,template=line.split('\t')
            fossils.append(dict(world=world,writerCX=cx,writerCZ=cz,origin=pos,biome=biome,rotation=rotation,template=template))
    required={(p['world'],p['writerCX'],p['writerCZ']) for p in points if p['feature']=='fossil_lower'}
    observed={(int(o['world']),int(o['writerCX']),int(o['writerCZ'])) for o in fossils if o['biome'] in ('desert','swamp','mangrove_swamp')}
    if not required<=observed:raise ValueError(f'Missing fossil placement origins {required-observed}')
    if fossils:save(RESULTS/'fossil_placements.tsv',fossils)
    print(f'{len(centers)} fresh centered worlds reproduced {len(measurements)} categories including exact block coordinates, biome, and writer attribution.')
if __name__=='__main__':main()
