"""All facet slacks and vertex/facet cores of nonsymmetric integer Minkowski sums and lifts."""
from collections import Counter
from functools import reduce
from heapq import heapify, heappop, heappush
from itertools import combinations, product
from math import gcd


def dot(x, y):
    return sum(a*b for a,b in zip(x,y))


def sub(x,y):
    return tuple(a-b for a,b in zip(x,y))


def det(a):
    if not a:
        return 1
    return sum((-1)**j * v * det(tuple(r[:j]+r[j+1:] for r in a[1:])) for j,v in enumerate(a[0]) if v)


def normal(rows):
    v = tuple((-1)**j * det(tuple(r[:j]+r[j+1:] for r in rows)) for j in range(4))
    g = reduce(gcd,v)
    return tuple(a//g for a in v) if g else ()


def rank(rows):
    piv = {}
    for row in rows:
        v = tuple(row)
        for i,w in sorted(piv.items()):
            if v[i]:
                v = tuple(w[i]*a-v[i]*b for a,b in zip(v,w))
                g=reduce(gcd,v)
                if g:
                    v=tuple(a//g for a in v)
        if any(v):
            piv[next(i for i,x in enumerate(v) if x)]=v
    return len(piv)


def dim(points):
    return rank(sub(p,points[0]) for p in points[1:])


def core(sets, nv, asymmetric):
    adj = [set() for _ in range(nv+len(sets))]
    for j,sites in enumerate(sets,nv):
        for i in sites:
            adj[i].add(j)
            adj[j].add(i)
    if asymmetric:
        colors=[int(i>=nv) for i in range(len(adj))]
        while len(set(colors))<len(adj):
            signatures={}
            refined=[]
            for i,neighbors in enumerate(adj):
                key=(colors[i],tuple(sorted(colors[j] for j in neighbors)))
                refined.append(signatures.setdefault(key,len(signatures)))
            assert len(signatures)>len(set(colors))
            colors=refined
    deg=[len(a) for a in adj]
    todo=[(d,i) for i,d in enumerate(deg)]
    heapify(todo)
    out=0
    while todo:
        d,i=heappop(todo)
        if deg[i]!=d:
            continue
        deg[i]=-1
        out=max(d,out)
        for j in adj[i]:
            if deg[j]>=0:
                deg[j]-=1
                heappush(todo,(deg[j],j))
    return out


def certify(points, candidates, asymmetric=False):
    assert dim(points)==4
    planes={}
    for v in candidates:
        if v in planes:
            continue
        ds=[dot(p,v) for p in points]
        hi=max(ds)
        ids=[i for i,d in enumerate(ds) if d==hi]
        if dim([points[i] for i in ids])==3:
            planes[v]=(hi,ids)
    incident=[[] for p in points]
    for v,(_,ids) in planes.items():
        for i in ids:
            incident[i].append(v)
    vs=[i for i,l in enumerate(incident) if rank(l)==4]
    index={i:j for j,i in enumerate(vs)}
    faces=[[index[i] for i in ids if i in index] for _,ids in planes.values()]
    assert all(dim([points[vs[i]] for i in face])==3 for face in faces)
    return vs,planes,core(faces,len(vs),asymmetric)


def directions(triples):
    dirs=set()
    for rows in triples:
        v=normal(rows)
        if v:
            dirs.update((v,tuple(-x for x in v)))
    return dirs


def embed(shape, basis):
    return [tuple(sum(a*v[j] for a,v in zip(p,basis)) for j in range(4)) for p in shape]


def minkowski(factors):
    points=sorted(set(tuple(map(sum,zip(*p))) for p in product(*factors)))
    edges=set(sub(x,y) for fac in factors for x,y in combinations(fac,2))
    vs,F,degen=certify(points,directions(combinations(edges,3)),asymmetric=True)
    vset=set(vs)
    assert all(2*len(vset.intersection(ids))<len(vs) for h,ids in F.values())
    assert any(sum(i in ids for h,ids in F.values())>4 for i in vs)
    types=Counter()
    for u in F:
        local=[]
        for fac in factors:
            h=max(dot(p,u) for p in fac)
            local.append(dim([p for p in fac if dot(p,u)==h]))
        assert sum(local)==3
        types[tuple(sorted(i for i in local if i))]+=1
    return len(vs),len(F),degen,len(points)*len(F),dict(types)


def quadratic_lift(bound):
    # A lattice simplex and a positive definite nonseparable quadratic.
    base=[(x,y,z) for x in range(bound+1) for y in range(bound+1-x) for z in range(bound+1-x-y)]
    pts=[(x,y,z,3*x*x+4*y*y+5*z*z+x*y+2*x*z+y*z) for x,y,z in base]
    triples=((sub(b,a),sub(c,a),sub(d,a)) for a,b,c,d in combinations(pts,4))
    vs,F,k=certify(pts,directions(triples))
    assert len(vs)==len(pts) and k<=8
    for v,(_,ids) in F.items():
        if v[3]<0:
            parities={tuple(a%2 for a in base[i]) for i in ids}
            assert len(parities)==len(ids)<=8
        if v[3]>0:
            assert len(ids)<=4
    return len(vs),len(F),k,len(pts)*len(F)


if __name__=='__main__':
    def polygon(m):
        return [(i,i*i) for i in range(m)]
    planes=[[(1,0,0,0),(0,1,0,0)],[(0,0,1,0),(0,0,0,1)],[(2,3,5,11),(7,-2,3,-5)]]
    polygons=[embed(polygon(m),v) for m,v in zip((5,4,3),planes)]
    pyramid=embed([(0,0,0),(3,0,0),(3,2,0),(0,2,0),(1,1,3)],
                  [(2,-5,7,3),(5,3,11,-2),(-3,2,5,7)])
    simplex=[(0,0,0,0),(2,-3,7,1),(5,9,2,-8),(11,3,-2,4),(-3,5,6,9)]
    for factors, expected in (
        (polygons, (44,33,4,1980)),
        ([*polygons[:2],pyramid], (62,55,5,5500)),
        ([*polygons[:2],simplex], (66,65,5,6500)),
    ):
        result=minkowski(factors)
        assert result[:4]==expected
        print('Minkowski vertices, facets, degeneracy, slacks, dimensions:',result)
    for m, expected in ((2,(10,11,4,110)), (3,(20,24,4,480))):
        result=quadratic_lift(m)
        assert result==expected
        print('lift vertices, facets, degeneracy, slacks:',result)
