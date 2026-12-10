"""Exact small-width certificates for translated XOR graphs."""
from collections import Counter
from itertools import product
from random import Random
import json


def value(label, z, m):
    a, b, g = label
    return (b + (((z+a) % m) ^ g)) % m


def cube(word):
    # At letter 0/1 fix V to 0/1. At letter 2/3 fix U to 0/1.
    g = sum((s >> 1) << i for i, s in enumerate(word))
    fixed_u = sum((s == 3) << i for i, s in enumerate(word))
    fixed_v = sum((s == 1) << i for i, s in enumerate(word))
    return g, fixed_u, fixed_v


def triple(word):
    g, u, v = cube(word)
    return -u-v, u-v-g, g


def rotate(t, m):
    a, b, g = t
    parity = (b-a+g) % 2
    # (z+w-parity)/2 and (z-w+parity)/2 in Z_(m/2).
    return (parity, ((b-a+g-parity)//2) % (m//2),
            ((-a-b-g+parity)//2) % (m//2), g % (m//2))


def submask(x):
    s = x
    while True:
        yield s
        if s == 0:
            return
        s = (s-1) & x


def expanded(t, m):
    parity, a, b, g = rotate(t, m)
    h = m//2
    us = {(a+x) % h for x in submask((h-1) ^ g)}
    vs = {(b+x) % h for x in submask(g)}
    return parity, us, vs


def allowed(r, m):
    # One mask per side; characterize the two-dimensional difference table.
    g = m//4
    for a in range(m):
        observed = {(value((a, 0, g), z, m)-value((0, 0, g), z, m)) % m for z in range(m)}
        expected = set()
        if a % (m//2) != g:
            expected.add(a)
        if a % (m//2) != 0:
            expected.add((a+m//2) % m)
        assert observed == expected


def transfer(l, r, state):
    al, bl, gl = (l>>2, (l>>1)&1, l&1)
    ar, br, gr = (r>>2, (r>>1)&1, r&1)
    result = 0
    for z in range(2):
        xl = z+al+(state&1)
        xr = z+ar+((state>>2)&1)
        yl = bl+((xl&1)^gl)+((state>>1)&1)
        yr = br+((xr&1)^gr)+((state>>3)&1)
        if (yl ^ yr) & 1 == 0:
            dest = (xl>>1) + 2*(yl>>1) + 4*(xr>>1) + 8*(yr>>1)
            result |= 1 << dest
    return result


TRANS = [[[transfer(l,r,s) for s in range(16)] for r in range(8)] for l in range(8)]


def pack(label, width):
    a,b,g = label
    return sum((((a>>i&1)*4+(b>>i&1)*2+(g>>i&1)) << (3*i)) for i in range(width))


def trie_report(left, right, width):
    # Each node stores a suffix table of 16-bit sets of admissible entering carries.
    def build(ids, depth):
        if depth == width:
            return [65535], {}, ids
        bins = {}
        for i in ids:
            bins.setdefault((words[i]>>(3*depth))&7, []).append(i)
        kids = {r:build(v,depth+1) for r,v in bins.items()}
        tables = [0] * (8**(width-depth))
        for r, (suffix,_,_) in kids.items():
            for j, tail in enumerate(suffix):
                for l, states in enumerate(TRANS):
                    tables[8*j+l] |= sum(1<<s for s, reach in enumerate(states[r]) if reach & tail)
        return tables, kids, []
    words = [pack(x,width) for x in right]
    root = build(range(len(right)),0)
    out = set()
    def query(node, suffix, active, i):
        table, kids, ids = node
        if not active & table[suffix]:
            return
        if not kids:
            out.update((i,j) for j in ids)
        for r, kid in kids.items():
            dest = 0
            for s, reach in enumerate(TRANS[suffix&7][r]):
                if active >> s & 1:
                    dest |= reach
            query(kid,suffix>>3,dest,i)
    for i, x in enumerate(left):
        query(root,pack(x,width),1,i)
    return out


def poly_certificate():
    ys = [list(range(i,4)) for i in range(4)]
    sq = [list(product(y,repeat=2)) for y in ys]
    cubes = sum((list(product(y,repeat=3)) for y in ys),[])
    p = Counter()
    for u,v in product(cubes,repeat=2):
        p[tuple(sorted(u+v))] += 27
    for i in range(4):
        addends = sum((v for j,v in enumerate(sq) if j!=i),[])
        for u,v,w in product(addends,repeat=3):
            p[tuple(sorted(u+v+w))] -= 4
    assert len(p)==84 and min(p.values())==0
    return dict(monomials=len(p), positive=sum(c>0 for c in p.values()), maximum=max(p.values()))


def main():
    rng = Random(87301)
    print(json.dumps(poly_certificate()))
    for r in range(2,9):
        m = 1<<r
        allowed(r,m)
        tests = list(product(range(m),repeat=3)) if r<=4 else [tuple(rng.randrange(m) for _ in range(3)) for _ in range(1000)]
        for t in tests:
            p, us, vs = expanded(t,m)
            points = set()
            for z in range(m):
                w = value(t,z,m)
                assert (z+w)%2==p
                points.add((((z+w-p)//2)%(m//2),((z-w+p)//2)%(m//2)))
            assert points==set(product(us,vs))
        words = list(product(range(4),repeat=r-1)) if r<=4 else [tuple(rng.choices(range(4),k=r-1)) for _ in range(80)]
        graphs = [set((z,value(triple(w),z,m)) for z in range(m)) for w in words]
        edges = 0
        for i,x in enumerate(words):
            for j,y in enumerate(words):
                expect = all(a != (b^1) for a,b in zip(x,y))
                assert expect == bool(graphs[i] & graphs[j])
                edges += expect
        row = dict(r=r,rotation_tests=len(tests),tensor_pairs=len(words)**2,tensor_edges=edges)
        if r<=4:
            ls,rs = [rng.choices(tests,k=m) for _ in range(2)]
            got = trie_report(ls,rs,r)
            brute = {(i,j) for i,l in enumerate(ls) for j,h in enumerate(rs) if any(value(l,z,m)==value(h,z,m) for z in range(m))}
            assert got==brute
            row['trie_answers']=len(got)
        print(json.dumps(row))


if __name__=='__main__':
    main()
