import argparse
import collections
import csv
import itertools
from pathlib import Path

fields = 'world scanCX scanCZ rank size26 size6 chunks26 chunks6 writers26 writers6 anchor26 anchor6 min26 max26 min6 max6 spawn distanceSquared biome features26 features6 sources26 sources6'.split()
names = {1:'fossil_lower',18:'ore_diamond',19:'ore_diamond_medium',20:'ore_diamond_large',21:'ore_diamond_buried'}
directions = [d for d in itertools.product((-1,0,1), repeat=3) if any(d)]
face = [d for d in directions if sum(map(abs,d))==1]
def fmt(p):return ','.join(map(str,p))
def distance(p,s):return (p[0]-s[0])**2+(p[2]-s[2])**2
def components(points,adj):
    left=set(points)
    while left:
        block=left.pop()
        queue=[block]
        for x,y,z in queue:
            for dx,dy,dz in adj:
                p=x+dx,y+dy,z+dz
                if p in left:left.remove(p);queue.append(p)
        yield queue

def counts(items):
    return '|'.join(k+'='+str(v) for k,v in sorted(collections.Counter(items).items()))
def describe(blocks,comp,spawn):
    anchor=min(comp,key=lambda p:(distance(p,spawn),p))
    data=[blocks[p] for p in comp]
    return dict(size=len(comp), chunks=len({(p[0]//16,p[2]//16) for p in comp}),
                writers=len({(cx,cz) for _,_,cx,cz in data}), anchor=fmt(anchor),
                lo=fmt(tuple(map(min,zip(*comp)))),hi=fmt(tuple(map(max,zip(*comp)))),
                biome=blocks[anchor][0],distance=distance(anchor,spawn),
                features=counts(names[id] for _,id,_,_ in data),
                sources=counts(f'{names[id]}@{cx},{cz}' for _,id,cx,cz in data))

def measure(paths,face_rows=None,world_rows=None):
    results=[]; evidence={}
    for path in paths:
        with open(path) as f:
            parse=(s.rstrip().split('\t') for s in f if s.strip())
            for (w,x,z),group in itertools.groupby(parse,key=lambda a:tuple(map(int,a[:3]))):
                blocks={}
                for _,_,_,spawn,xyz,biome,id,cx,cz in group:
                    p=tuple(map(int,xyz.split(',')));blocks[p]=(biome,int(id),int(cx),int(cz))
                spawn=tuple(map(int,spawn.split(',')))
                comps=sorted(components(blocks,directions),key=lambda c:(-len(c),min(c)))
                maxface=0
                for i,c in enumerate(comps,1):
                    faces=sorted(components(c,face),key=lambda g:(-len(g),min(g)))
                    s=faces[0]
                    maxface=max(maxface,len(s))
                    if len(c)<12:continue
                    if face_rows is not None:
                        for sub in faces:
                            if len(sub)<12:break
                            part=describe(blocks,sub,spawn)
                            face_rows.append(dict(world=w,scanCX=x,scanCZ=z,parentRank=i,parentSize26=len(c),**part))
                    a,b=describe(blocks,c,spawn),describe(blocks,s,spawn)
                    row=[w,x,z,i,a['size'],b['size'],a['chunks'],b['chunks'],a['writers'],b['writers'],
                         a['anchor'],b['anchor'],a['lo'],a['hi'],b['lo'],b['hi'],fmt(spawn),a['distance'],a['biome'],
                         a['features'],b['features'],a['sources'],b['sources']]
                    results.append(dict(zip(fields,row)))
                    set_s=set(s)
                    evidence[(w,x,z,i)]=[(p,blocks[p],p in set_s) for p in sorted(c)]
                if world_rows is not None:
                    inside=sum(abs(p[0]//16-x)<=1 and abs(p[2]//16-z)<=1 for p in blocks)
                    world_rows.append(dict(world=w,scanCX=x,scanCZ=z,spawn=fmt(spawn),oreIn3x3=inside,
                        oreIncludingBoundaryClosure=len(blocks),max26=len(comps[0]),max6=maxface))
    return results,evidence

def select(rows):
    def mixed(r):return 'fossil_lower' in r['features26'] and 'ore_diamond' in r['features26']
    def pure(r):return 'fossil_lower' not in r['features26']
    def four(r):return r['features26'].count('ore_diamond')==4
    def single(r):return r['chunks26']==1 and r['writers26']==1
    def multi(r):return r['chunks26']>=2 and r['writers26']>=2
    with open('results/near_realizations.tsv') as stream:
        near_worlds={int(row['world']) for row in csv.DictReader(stream,delimiter='\t')}
    choices={
        'single_pure_four':lambda r:single(r) and pure(r) and four(r),
        'multi_pure_four':lambda r:multi(r) and pure(r) and four(r),
        'single_pure_any':lambda r:single(r) and pure(r),
        'multi_pure_any':lambda r:multi(r) and pure(r),
        'single_mixed':lambda r:single(r) and mixed(r),
        'multi_mixed':lambda r:multi(r) and mixed(r),
        'four_source':lambda r:r['chunks26']>=4 and r['writers26']>=4,
        'three_source':lambda r:r['writers26']>=3 and r['chunks26']>=3,
        'spawn_128':lambda r:r['distanceSquared']<=128**2,
        'spawn_16':lambda r:r['distanceSquared']<=16**2,
        'spawn_2':lambda r:r['distanceSquared']<=4,
        'near_nonorigin_lattice':lambda r:r['distanceSquared']<=128**2 and r['world'] in near_worlds,
        'strongest_face':lambda r:True,
    }
    selected={}
    for k,pred in choices.items():
        eligible=[r for r in rows if pred(r)]
        if eligible:
            key1='size6' if k=='strongest_face' else 'size26'
            key2='size26' if k=='strongest_face' else 'size6'
            selected[k]=max(eligible,key=lambda r:(r[key1],r[key2],-r['distanceSquared'],-r['world']))
    return selected

def face_points(row,evidence):
    key=(int(row['world']),int(row['scanCX']),int(row['scanCZ']),int(row['parentRank']))
    points={p:data for p,data,_ in evidence[key]}
    anchor=tuple(map(int,row['anchor'].split(',')))
    group=next(c for c in components(points,face) if anchor in c)
    return sorted((p,points[p]) for p in group)

def select_faces(faces):
    choices={}
    for f in faces:
        single=f['chunks']==1 and f['writers']==1
        multi=f['chunks']>1 and f['writers']>1
        if not (single or multi):continue
        mixed='fossil_lower' in f['features'] and 'ore_diamond' in f['features']
        pure='fossil_lower' not in f['features']
        four=f['features'].count('ore_diamond')==4
        if not (mixed or pure):continue
        prefix='single_' if single else 'multi_'
        names=[prefix+('mixed' if mixed else 'pure_any')]
        if pure and four:names.append(prefix+'pure_four')
        for name in names:
            best=choices.get(name)
            if best is None or (f['size'],f['parentSize26'],-f['distance'])>(best['size'],best['parentSize26'],-best['distance']):choices[name]=f
    return choices

def save(path,rows,fields):
    with Path(path).open('w') as f:
        wr=csv.DictWriter(f,fieldnames=fields,delimiter='\t',lineterminator='\n');wr.writeheader();wr.writerows(rows)

if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('blocks',nargs='+')
    args.add_argument('--centers')
    a=args.parse_args()
    faces=[];worlds=[]
    rows,evidence=measure(a.blocks,faces,worlds);selected=select(rows)
    centers=[]
    for k,r in selected.items():
        print(k,*[r[f] for f in ('size26','size6','world','anchor26','chunks26','writers26','distanceSquared','features26')],sep='\t')
        lo=list(map(int,r['min26'].split(',')));hi=list(map(int,r['max26'].split(',')))
        centers.append((r['world'],(lo[0]+hi[0])//32,(lo[2]+hi[2])//32))
    if a.centers:Path(a.centers).write_text(''.join(' '.join(map(str,w))+'\n' for w in dict.fromkeys(centers)))
