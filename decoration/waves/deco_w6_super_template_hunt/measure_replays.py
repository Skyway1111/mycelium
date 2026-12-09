import collections
import csv
import gzip
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'deco_w4_mega_diamond_vein'))
from measure import measure, describe, components, directions, face

def tsv(path):
    with path.open() as f:return list(csv.DictReader(f,delimiter='\t'))

def save(path,rows):
    with path.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),delimiter='\t',lineterminator='\n')
        writer.writeheader();writer.writerows(rows)

def run(manifests):
    all_rows=[];raw_blocks={}
    for manifest in manifests:
        lookup={(int(r['world']),int(r['cx']),int(r['cz'])):r for r in tsv(manifest)}
        path=Path('.build')/(manifest.stem+'.blocks')
        rows, evidence=measure([path])
        all_overlay=collections.Counter()
        for line in path.read_text().splitlines():
            w,x,z,_,_,_,id,cx,cz=line.split('\t')
            if id=='1' and (cx,cz)==(x,z):all_overlay[int(w),int(x),int(z)]+=1
        observed=set()
        for r in rows:
            key=r['world'],r['scanCX'],r['scanCZ']
            meta=lookup[key];observed.add(key)
            items=evidence[key+(r['rank'],)]
            blocks={p:data for p,data,_ in items}
            central={p:data for p,data in blocks.items() if data[2:]==key[1:]}
            if not central:continue
            spawn=tuple(map(int,r['spawn'].split(',')))
            for scope in ('whole','writer'):
                sets=[list(blocks)] if scope=='whole' else components(central,directions)
                for group in sets:
                    if len(group)<25:continue
                    part=describe(blocks,group,spawn)
                    central_ore=sum(blocks[p][1]>=18 and blocks[p][2:]==key[1:] for p in group)
                    central_fossil=sum(blocks[p][1]==1 and blocks[p][2:]==key[1:] for p in group)
                    if not central_ore:continue
                    sub=max(components(group,face),key=lambda g:(len(g),tuple(min(g))))
                    core=describe(blocks,sub,spawn);fossils=sum(blocks[p][1]==1 for p in group)
                    row=dict(decoration=meta['decoration'],target=meta['mode'],world=key[0],cx=key[1],cz=key[2],scope=scope,
                        size26=len(group),size6=len(sub),ore26=len(group)-fossils,fossil26=fossils,
                        centralOre=central_ore,centralFossil=central_fossil,writerFossilTotal=all_overlay[key],chunks=part['chunks'],writers=part['writers'],anchor26=part['anchor'],anchor6=core['anchor'],
                        min26=part['lo'],max26=part['hi'],features26=part['features'],sources26=part['sources'])
                    all_rows.append(row)
                    membership=set(sub)
                    raw_blocks[(key,scope,part['anchor'])]=[(p,blocks[p],p in membership) for p in sorted(group)]
        # Each request must have generated a region, including weak worlds.
        regions={tuple(map(int,line.split('\t')[:3])) for line in path.read_text().splitlines()}
        if regions!=set(lookup):raise ValueError(f'{manifest}: incomplete replay')
    unique={tuple(row.values()):row for row in all_rows}
    all_rows=sorted(unique.values(),key=lambda r:(r['scope'],r['target'],-r['size26'],-r['size6']))
    save(Path('results/verified.tsv'),all_rows)
    winners=[]
    for title,scope,mixed,one,by,target in (
            ('pure_one_writer','whole',False,1,'size26','pure'),('pure_faces_one_writer','whole',False,1,'size6','pure'),
            ('pure_one_occupied','whole',False,2,'size26','pure'),('pure_faces_one_occupied','whole',False,2,'size6','pure'),
            ('mixed_one_writer','whole',True,1,'size26','fossil'),('mixed_one_occupied','whole',True,2,'size26','fossil'),
            ('mixed_rich_at_peak','whole',True,1,'rich','fossil'),
            ('pure_writer_subgraph','writer',False,0,'size26','pure'),('mixed_writer_subgraph','writer',True,0,'size26','fossil'),
            ('neighbor_pure','whole',False,3,'size26','neighbor_pure'),('neighbor_mixed','whole',True,3,'size26','neighbor_fossil'),
            ('neighbor_incidental_mixed','whole',True,3,'size26','neighbor_pure')):
        pool=[r for r in all_rows if r['scope']==scope and bool(r['fossil26'])==mixed and r['target']==target and (not target.endswith('fossil') or r['centralFossil']) and
              (one not in (1,2) or r['writers']==1) and (one!=2 or r['chunks']==1) and (one!=3 or r['writers']>=2)]
        if pool:
            r=max(pool,key=lambda r:(r['size26'],r['fossil26'],r['size6']) if by=='rich' else (r[by],r['size26'],r['size6']))
            winners.append(dict(category=title,**r))
    save(Path('results/winners.tsv'),winners)
    with gzip.open('results/winner_blocks.tsv.gz','wt') as f:
        print('category','world','x','y','z','biome','featureId','writerX','writerZ','inLargest6',sep='\t',file=f)
        for r in winners:
            key=(r['world'],r['cx'],r['cz'])
            for p,(biome,feature,x,z),in_face in raw_blocks[key,r['scope'],r['anchor26']]:
                print(r['category'],r['world'],*p,biome,feature,x,z,int(in_face),sep='\t',file=f)

if __name__=='__main__':run([Path(p) for p in sys.argv[1:]])
