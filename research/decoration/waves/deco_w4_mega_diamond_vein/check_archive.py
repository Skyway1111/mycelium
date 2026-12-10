"""Independent union-find check of the archived terrain census."""
import csv
import gzip
import itertools

def maximum(points,offsets):
    parent={p:p for p in points}
    sizes=dict.fromkeys(points,1)
    def root(p):
        while p!=parent[p]:
            parent[p]=parent[parent[p]]
            p=parent[p]
        return p
    for p in points:
        x,y,z=p
        for dx,dy,dz in offsets:
            q=x+dx,y+dy,z+dz
            if q not in parent:continue
            a,b=root(p),root(q)
            if a==b:continue
            if sizes[a]<sizes[b]:a,b=b,a
            parent[b]=a;sizes[a]+=sizes[b]
    return max(sizes.values(),default=0)

def key(r):return r['world'],int(r['scanCX']),int(r['scanCZ'])
with open('results/verified_worlds.tsv') as f:
    census={key(r):r for r in csv.DictReader(f,delimiter='\t')}
half=[d for d in itertools.product((-1,0,1),repeat=3) if d>(0,0,0)]
faces=[d for d in half if sum(map(abs,d))==1]
regions=total=0
with gzip.open('results/terrain_blocks.tsv.gz','rt') as f:
    for k,group in itertools.groupby(csv.DictReader(f,delimiter='\t'),key=key):
        pts={tuple(map(int,r['block'].split(','))) for r in group}
        r=census.pop(k)
        inside=sum(max(abs(x//16-k[1]),abs(z//16-k[2]))<=1 for x,_,z in pts)
        actual=inside,len(pts),maximum(pts,half),maximum(pts,faces)
        expected=tuple(int(r[i]) for i in ('oreIn3x3','oreIncludingBoundaryClosure','max26','max6'))
        if actual!=expected:raise AssertionError((k,actual,expected))
        regions+=1;total+=len(pts)
assert not census
print(f'Union-find matched both maxima in {regions} regions covering {total} measured diamond blocks.')
