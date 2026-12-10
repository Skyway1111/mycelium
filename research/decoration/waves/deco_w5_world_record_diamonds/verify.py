import argparse
import collections
import csv
from pathlib import Path
import subprocess
import measure

def read(name):
    with Path(name).open() as f:
        return list(csv.DictReader(f,delimiter='\t'))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--blocks',help='Check an existing centered TerrainProbe dump')
    args=parser.parse_args()
    winners=read('results/winners.tsv')
    saved=collections.defaultdict(dict)
    for r in read('results/winner_blocks.tsv'):
        p=tuple(int(r[k]) for k in ('x','y','z'))
        saved[r['category']][p]=(r['biome'],r['feature'],int(r['writerCX']),int(r['writerCZ']),int(r['inFace']))
    if args.blocks:dump=Path(args.blocks)
    else:
        subprocess.run(['./game.sh','compile'],check=True)
        centers=list(dict.fromkeys((r['world'],r['replayCX'],r['replayCZ']) for r in winners))
        dump=Path('.build/independent.blocks')
        with dump.open('w') as out:
            subprocess.run(['./game.sh','TerrainProbe'],input=''.join(' '.join(c)+'\n' for c in centers),text=True,stdout=out,check=True)
    rows,evidence=measure.measure([dump])
    for winner in winners:
        label=winner['category'];expected=saved[label];w=int(winner['world'])
        cx,cz=int(winner['replayCX']),int(winner['replayCZ'])
        group=next((r for r in rows if (r['world'],r['scanCX'],r['scanCZ'])==(w,cx,cz) and
                    set(p for p,_,_ in evidence[w,cx,cz,r['rank']])==set(expected)),None)
        if not group:raise AssertionError(f'{label} coordinate mismatch')
        blocks={p:(bio,measure.names[ft],ox,oz) for p,(bio,ft,ox,oz),_ in evidence[w,cx,cz,group['rank']]}
        assert all(blocks[p]==v[:4] for p,v in expected.items()),label
        assert group['spawn']==winner['spawn'] and group['min26']==winner['min26'] and group['max26']==winner['max26'],label
        assert group['sources26']==winner['sources26'] and group['features26']==winner['features26'],label
        face={p for p,v in expected.items() if v[4]}
        # Independently join face neighbors using only the three positive axes.
        parent={p:p for p in blocks}
        def root(p):
            while parent[p]!=p:
                parent[p]=parent[parent[p]];p=parent[p]
            return p
        for x,y,z in blocks:
            for q in [(x+1,y,z),(x,y+1,z),(x,y,z+1)]:
                if q in parent:parent[root(q)]=root((x,y,z))
        components=collections.defaultdict(set)
        for p in blocks:components[root(p)].add(p)
        assert face in components.values() and len(face)==int(winner['size6']),label
        assert len(blocks)==int(winner['size26']),label
        if label!='pure6':assert len(face)==max(map(len,components.values())),label
        for x,y,z in blocks:
            for dx,dy,dz in measure.directions:
                if (dx,dy,dz)<=(0,0,0) or abs(dx)+abs(dy)+abs(dz)==1:continue
                q=(x+dx,y+dy,z+dz)
                if q in parent:parent[root(q)]=root((x,y,z))
        assert len({root(p) for p in blocks})==1,label
        for n,pts in [(26,blocks),(6,face)]:
            assert measure.counts(blocks[p][1] for p in pts)==winner[f'features{n}'],label
            assert measure.counts(f'{blocks[p][1]}@{blocks[p][2]},{blocks[p][3]}' for p in pts)==winner[f'sources{n}'],label
            assert len({(p[0]//16,p[2]//16) for p in pts})==int(winner[f'occupied{n}']),label
            assert len({blocks[p][2:] for p in pts})==int(winner[f'writers{n}']),label
        spawn=tuple(map(int,winner['spawn'].split(',')))
        anchor=min(face if label=='pure6' else blocks,key=lambda p:(measure.distance(p,spawn),p))
        assert winner['teleport']=='/tp @s '+' '.join(map(str,anchor)),label
        assert blocks[anchor][0]==winner['biome'] and measure.distance(anchor,spawn)==int(winner['distanceSquared']),label
        print(f"{label} {w} {len(blocks)}/{len(face)} {winner['teleport']}")
    print(f'{len(winners)} category measurements passed centered block, provenance, connectivity, and teleport checks.')
if __name__=='__main__':main()
