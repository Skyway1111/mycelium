"""Exact additive and branch-independent match dimensions on non-Cartesian delta fibers."""
import collections
import json
import sys


def insert(span, x):
    while x:
        i = x.bit_length() - 1
        if i not in span:
            span[i] = x
            return True
        x ^= span[i]
    return False


def test(n, points, k, geometry):
    groups = [[] for _ in range(k)]
    for j in range(n):
        groups[j*k//n if geometry == 0 else j%k].append(j)
    masks = [sum(1 << j for j in g) for g in groups]
    values = [{u & mask for u, _, _ in points} for mask in masks]
    columns = []
    num = 0
    for group in values:
        columns.append({v: 1 << (i+num) for i, v in enumerate(sorted(group))})
        num += len(group)
    residual = {}
    forbidden = {}
    variation = {}
    piv = {}
    reps = [{}, {}]
    anchor = points[0][1] ^ points[0][2]
    for u,l,r in points:
        labels = [u & mask for mask in masks]
        if k == 2 and len(forbidden)<n:
            for j,v in enumerate((l,r)):
                insert(forbidden,v^reps[j].setdefault(labels[j],v))
        x = l ^ r
        if len(variation) < n:
            insert(variation,x^anchor)
        if len(residual) == n:
            continue
        a = sum(c[label] for c,label in zip(columns,labels))
        while a:
            i = a.bit_length()-1
            if i not in piv:
                piv[i] = (a,x)
                break
            b,y = piv[i]
            a ^= b
            x ^= y
        if not a:
            insert(residual,x)
    combined = dict(residual)
    for x in variation.values():
        insert(combined,x)
    box = 1
    for v in values:
        box *= len(v)
    return dict(lists=k,geometry=geometry,records=num,box=box,
                xor_dim=n-len(residual),strict_dim=n-len(forbidden) if k==2 else None,
                active_xor=len(combined)-len(residual))


def main():
    for n in map(int,sys.argv[1:]):
        groups = collections.defaultdict(list)
        for line in open(f'members{n}.txt'):
            d,u,l,r=map(int,line.split())
            groups[d].append((u,l,r))
        for low,points in groups.items():
            for k in (2,3,4):
                for typ in (0,1):
                    print(json.dumps(dict(n=n,D_low=low,members=len(points),**test(n,points,k,typ))))


if __name__ == '__main__':
    main()
