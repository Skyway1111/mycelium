import csv
import gzip
import heapq
import itertools
import os
import sys
import subprocess
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'deco_w4_mega_diamond_vein'))
import measure as mc

def table(path):
    with Path(path).open() as f:return list(csv.DictReader(f,delimiter='\t'))

def save(path,rows,fields=None):
    with Path(path).open('w') as out:
        wr=csv.DictWriter(out,fieldnames=fields or list(rows[0]),delimiter='\t',lineterminator='\n')
        wr.writeheader();wr.writerows(rows)

def key(r):return tuple(int(r[k]) for k in ('world','cx','cz'))

def choose(stage,limit):
    scorefields=['floor6','floor26','floorMixed','solid6','solid26','solidMixed']
    previous={key(r) for f in Path('.build').glob('manifest-*.tsv') for r in table(f)}
    heaps={s:[] for s in scorefields}
    for path in Path('.build').glob('scores-*.tsv'):
        with path.open() as f:
            for r in csv.DictReader(f,delimiter='\t'):
                floor6=int(r['floor6']);floor26=int(r['floor26'])
                for s,heap in heaps.items():
                    value=int(r[s])
                    if not value or len(heap)==limit and value<heap[0][0][0]:continue
                    region=key(r)
                    if region in previous:continue
                    rank=(value,floor6,floor26,*(-i for i in region))
                    if len(heap)<limit:heapq.heappush(heap,(rank,r))
                    elif rank>heap[0][0]:heapq.heapreplace(heap,(rank,r))
    chosen={}
    priorities=['floor6']*5+['floor26']*2+['floorMixed']*2+['solid6','solid26']
    streams={s:iter(r for _,r in sorted(heap,reverse=True)) for s,heap in heaps.items()}
    if stage=='fusion':
        priorities=['floorMixed','solidMixed']
        streams={s:streams[s] for s in priorities}
    for s in itertools.cycle(priorities):
        if len(chosen)>=limit or not streams:break
        if s not in streams:continue
        for r in streams[s]:
            if key(r) not in chosen and key(r) not in previous:
                chosen[key(r)]=dict(reason=s,**r);break
        else:del streams[s]
    path=Path(f'.build/manifest-{stage}.tsv');save(path,list(chosen.values()))
    return list(chosen.values())

def generate(stage,rows):
    jobs=min(len(rows),max(1,int(os.environ.get("REPLAY_JOBS","2"))))
    def lane(i):
        raw=Path(f'.build/{stage}-{i}.blocks')
        with raw.with_suffix('.tmp').open('w') as out,Path(f'logs/{stage}-{i}.log').open('w') as log:
            inp=''.join(' '.join(map(str,key(r)))+'\n' for r in rows[i::jobs])
            if inp:subprocess.run(['./replay.sh'],input=inp,text=True,stdout=out,stderr=log,check=True)
        raw.with_suffix('.tmp').replace(raw)
    with ThreadPoolExecutor(jobs) as pool:list(pool.map(lane,range(jobs)))
    Path(f".build/{stage}.lanes").write_text(str(jobs))

def uf(points,adj):
    parent={p:p for p in points}
    def root(p):
        while parent[p]!=p:parent[p]=parent[parent[p]];p=parent[p]
        return p
    for p in points:
        for d in adj:
            if d<=(0,0,0):continue
            q=tuple(a+b for a,b in zip(p,d))
            if q in parent:parent[root(q)]=root(p)
    parts=defaultdict(set)
    for p in points:parts[root(p)].add(p)
    return list(parts.values())

def summarize(path,lookup):
    body={tuple(int(r[k]) for k in ('x','y','z')) for r in table('results/core.tsv')}
    measured,evidence=mc.measure([path])
    entries=[]
    for r in measured:
        w,cx,cz=r['world'],r['scanCX'],r['scanCZ']
        meta=lookup[(w,cx,cz)]
        group={p:v for p,v,_ in evidence[w,cx,cz,r['rank']]}
        # Rank only components reached by this template writer.
        if not any(v[2:]==(meta['cx'],meta['cz']) and v[1]>=18 for v in group.values()):continue
        spawn=tuple(map(int,r['spawn'].split(',')))
        pure={p:v for p,v in group.items() if v[1]!=1}
        modes=[('pure',c) for c in mc.components(pure,mc.directions)]
        if len(group)>len(pure) and pure:modes.append(('fusion',list(group)))
        for mode,c in modes:
            if len(c)<18:continue
            face=max(mc.components(c,mc.face),key=lambda x:(len(x),tuple(-i for i in min(x))))
            large=mc.describe(group,c,spawn);small=mc.describe(group,face,spawn)
            if not any(group[p][2:]==(meta['cx'],meta['cz']) and group[p][1]>=18 for p in c):continue
            translated={(meta['cx']*16+x,y,meta['cz']*16+z) for x,y,z in body}
            retained=sum(p in translated and group[p][2:]==(meta['cx'],meta['cz']) and group[p][1]>=18 for p in c)
            if not retained:continue
            row=dict(coreWriterBlocks=retained,mode=mode,world=w,cx=meta['cx'],cz=meta['cz'],size6=len(face),size26=len(c),fossil26=sum(group[p][1]==1 for p in c),spawn=r['spawn'])
            for name,part in [('26',large),('6',small)]:
                for k in ('chunks','writers','anchor','lo','hi','biome','features','sources'):
                    row[k+name]=part[k]
            face_set=set(face)
            entries.append((row,{p:(*group[p],p in face_set) for p in c}))
    return entries

def publish():
    allrows=[];candidates=[];manifest=[];raw_files=[]
    for f in sorted(Path('.build').glob('manifest-*.tsv')):
        rows=table(f);stage=f.stem.removeprefix('manifest-')
        lookup={key(r):dict(cx=int(r['cx']),cz=int(r['cz'])) for r in rows}
        lanes=Path(f'.build/{stage}.lanes')
        jobs=int(lanes.read_text()) if lanes.exists() else 2
        paths=[Path(f'.build/{stage}-{i}.blocks') for i in range(jobs)]
        if not all(p.exists() for p in paths):continue
        present=set()
        for path in paths:
            raw_files.append(path)
            with path.open() as stream:present.update(tuple(map(int,line.split('\t',3)[:3])) for line in stream)
            for row,blocks in summarize(path,lookup):allrows.append(row);candidates.append((row,blocks))
        assert present==set(lookup)
        manifest.extend(dict(stage=stage,**r) for r in rows)
    save('results/finalists.tsv',manifest);save('results/verified.tsv',allrows)
    winners=[];members=[]
    for label,mode,size in [('pure6','pure','6'),('pure26','pure','26'),('fusion','fusion','26')]:
        subset=[c for c in candidates if c[0]['mode']==mode]
        if not subset:continue
        r,blocks=max(subset,key=lambda c:(c[0]['size'+size],c[0]['size6'],c[0]['size26'],-c[0]['world']))
        lo=tuple(map(int,r['lo26'].split(',')));hi=tuple(map(int,r['hi26'].split(',')))
        winner=dict(category=label,**r,replayCX=(lo[0]+hi[0])//32,replayCZ=(lo[2]+hi[2])//32,teleport='/tp @s '+r['anchor'+size].replace(',',' '))
        winners.append(winner)
        for p,(bio,id,x,z,face) in sorted(blocks.items()):
            members.append(dict(category=label,x=p[0],y=p[1],z=p[2],biome=bio,featureId=id,writerX=x,writerZ=z,inFace=int(face)))
    save('results/winners.tsv',winners);save('results/winner_blocks.tsv',members)
    with gzip.open('results/terrain_blocks.tsv.gz','wb',compresslevel=6) as dst:
        for path in raw_files:dst.write(path.read_bytes())
    return winners

def proof():
    winners=table('results/winners.tsv');members=table('results/winner_blocks.tsv')
    centers={(int(r['world']),int(r['replayCX']),int(r['replayCZ'])) for r in winners}
    raw=Path('.build/proof.blocks')
    with raw.open('w') as out,Path('logs/proof.log').open('w') as log:
        inp=''.join(f'{w} {cx} {cz} .build/proof-{w}.trace\n' for w,cx,cz in sorted(centers))
        subprocess.run(['./replay.sh'],input=inp,text=True,stdout=out,stderr=log,check=True)
    data=defaultdict(dict);spawns={}
    for l in raw.read_text().splitlines():
        w,cx,cz,spawn,xyz,bio,id,x,z=l.split('\t');k=tuple(map(int,(w,cx,cz)))
        data[k][tuple(map(int,xyz.split(',')))]=(bio,int(id),int(x),int(z));spawns[k]=spawn
    checks=[]
    for r in winners:
        k=tuple(int(r[i]) for i in ('world','replayCX','replayCZ'));g=data[k]
        if r['mode']=='pure':g={p:v for p,v in g.items() if v[1]!=1}
        actual=next(c for c in uf(g,mc.directions) if tuple(map(int,r['anchor26'].split(','))) in c)
        expected={tuple(int(b[j]) for j in ('x','y','z')):(b['biome'],int(b['featureId']),int(b['writerX']),int(b['writerZ']),int(b['inFace'])) for b in members if b['category']==r['category']}
        assert set(expected)==actual and all(g[p]==expected[p][:4] for p in actual)
        core={p for p,v in expected.items() if v[4]};pieces=uf(actual,mc.face)
        assert core in pieces and len(core)==max(map(len,pieces))
        body={(int(b['x'])+16*int(r['cx']),int(b['y']),int(b['z'])+16*int(r['cz'])) for b in table('results/core.tsv')}
        assert sum(p in body and g[p][1]>=18 and g[p][2:]==(int(r['cx']),int(r['cz'])) for p in actual)==int(r['coreWriterBlocks'])
        assert sum(g[p][1]==1 for p in actual)==int(r['fossil26'])
        assert spawns[k]==r['spawn']
        spawn=tuple(map(int,r['spawn'].split(',')))
        for suffix,pts in [('6',core),('26',actual)]:
            part=mc.describe(g,pts,spawn)
            assert len(pts)==int(r['size'+suffix])
            assert all(str(part[f])==r[f+suffix] for f in ('chunks','writers','anchor','lo','hi','biome','features','sources'))
        anchor=r['anchor6'] if r['category']=='pure6' else r['anchor26']
        assert r['teleport']=='/tp @s '+anchor.replace(',',' ')
        checks.append(dict(category=r['category'],world=k[0],replayCX=k[1],replayCZ=k[2],size6=len(core),size26=len(actual),matchedBlocks=len(actual)))
    save('results/replay_proof.tsv',checks)
    with open('results/fossil_placements.tsv','w') as f:
        print('world','cx','cz','position','biome','rotation','template',sep='\t',file=f)
        for w,_,_ in sorted(centers):f.write(Path(f'.build/proof-{w}.trace.fossils').read_text())

if __name__=='__main__':
    if sys.argv[1]=='publish':
        for r in publish():print(r['category'],r['world'],r['size6'],r['size26'],r['teleport'])
    elif sys.argv[1]=='proof':proof()
    else:
        stage,limit=sys.argv[1:];generate(stage,choose(stage,int(limit)))
