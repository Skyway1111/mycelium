"""Exact grouped reporters on the two physical restrictions, with duplicates."""
from collections import defaultdict
from random import Random
import json


def residue_report(left, right, d):
    # A right-prefix node stores all attainable residues for each left suffix.
    mask = (1 << 15)-1
    leaves = defaultdict(list)
    for j,y in enumerate(right):
        leaves[y].append(j)
    levels = [{} for _ in range(d+1)]
    levels[d] = {y:[1] for y in leaves}
    for i in reversed(range(d)):
        low = (1 << i)-1
        for child, row in levels[i+1].items():
            parent = child & low
            if parent not in levels[i]:
                levels[i][parent] = [0] * (1 << (d-i))
            dest = levels[i][parent]
            bit = child >> i
            for suffix,rs in enumerate(row):
                dest[suffix*2] |= rs
                shifted = ((rs << 1) & mask) | (rs >> 14)
                dest[suffix*2+1] |= shifted if bit else rs
    result = []
    for j,x in enumerate(left):
        def recurse(i, prefix, total):
            row = levels[i].get(prefix)
            if row is None or not (row[x >> i] >> (-total % 15)) & 1:
                return
            if i == d:
                result.extend((j,r) for r in leaves[prefix])
            else:
                recurse(i+1,prefix,total)
                recurse(i+1,prefix | (1<<i),total+((x>>i)&1))
        recurse(0,0,0)
    return result,sum(len(row) for table in levels for row in table.values())


def carry_report(left,right,k,step):
    # Bit c of an entering-state mask denotes carry c in z+step.
    leaves = defaultdict(list)
    for j,y in enumerate(right):
        leaves[y].append(j)
    levels = [{} for _ in range(k+1)]
    levels[k] = {y:[1] for y in leaves}
    def transitions(i, diff):
        digit = (step>>i)&1
        carry = digit ^ diff
        return carry, (3 if diff else (1<<digit))
    for i in reversed(range(k)):
        low = (1<<i)-1
        for child,row in levels[i+1].items():
            parent = child & low
            if parent not in levels[i]:
                levels[i][parent] = [0] * (1 << (k-i))
            dest = levels[i][parent]
            for abit in (0,1):
                carry,out = transitions(i,abit^(child>>i))
                for suf,states in enumerate(row):
                    if states & out: dest[2*suf+abit] |= 1<<carry
    result = []
    for j,x in enumerate(left):
        def recurse(i, prefix, states):
            row = levels[i].get(prefix)
            if row is None or not row[x>>i] & states: return
            if i == k:
                result.extend((j,r) for r in leaves[prefix])
            else:
                for b in (0,1):
                    carry,out = transitions(i,b^((x>>i)&1))
                    if states & (1<<carry): recurse(i+1,prefix | (b<<i),out)
        recurse(0,0,1)
    return result,sum(len(row) for table in levels for row in table.values())


def split_groups_report(left,right,d):
    middle=d//2
    low_mask=(1<<middle)-1
    rows,columns=defaultdict(list),defaultdict(list)
    for i,x in enumerate(left):
        rows[x>>middle].append((i,x&low_mask))
    for j,y in enumerate(right):
        columns[y&low_mask].append((j,y>>middle))
    out=[]
    for fixed_high, row in rows.items():
        for fixed_low, col in columns.items():
            bins=defaultdict(list)
            for j,y_high in col:
                bins[(fixed_high & y_high).bit_count()%15].append(j)
            for i,x_low in row:
                wanted=-(fixed_low & x_low).bit_count()%15
                out.extend((i,j) for j in bins.get(wanted,()))
    return out,len(rows)*len(columns)


if __name__ == "__main__":
    for k in (9,10,11):
        rng = Random(7091+k)
        # The step comes from the full physical construction when k=9 or 10.
        step = sum(1<<(3*i) for i in range(k//3))
        left = [rng.randrange(1<<k) for _ in range(1<<k)]
        right = [rng.randrange(1<<k) for _ in range(1<<k)]
        allowed = {z^(z+step) for z in range((1<<k)-step)}
        edges,cells = carry_report(left,right,k,step)
        assert sorted(edges) == [(i,j) for i,x in enumerate(left) for j,y in enumerate(right)
                                 if (x^y) in allowed]
        print(json.dumps(dict(test="carry",bits=k,suffix_entries=cells,pairs=len(edges))))
    for d in (7,10,13,16):
        rng = Random(15031+d)
        left = [rng.randrange(1<<d) for _ in range(512)]
        right = [rng.randrange(1<<d) for _ in range(512)]
        edges,cells = residue_report(left,right,d)
        split, blocks = split_groups_report(left,right,d)
        assert sorted(split) == sorted(edges)
        assert sorted(edges) == [(i,j) for i,x in enumerate(left) for j,y in enumerate(right)
                                 if (x&y).bit_count()%15==0]
        print(json.dumps(dict(test="mod15",bits=d,suffix_entries=cells,split_blocks=blocks,pairs=len(edges))))
