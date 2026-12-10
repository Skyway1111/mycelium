"""Compress the exact native signed-displacement language into residue-indexed intervals."""
from collections import Counter, defaultdict
from functools import cache
from fractions import Fraction
from pathlib import Path
import argparse
import json
import struct
from displacement import G, HERE, counts, packed


def merge(parts):
    result = []
    for lo, hi in sorted(parts):
        if result and lo <= result[-1][1] + 1:
            result[-1] = (result[-1][0], max(result[-1][1], hi))
        else:
            result.append((lo, hi))
    return tuple(result)


def generate():
    totals, roots, hist, steps = counts(64, 30, G)
    end = [packed(rel) for rel in hist]
    select = {root: sum(bool(root & rel) << j for j, rel in enumerate(end))
              for root in set(roots.values())}
    @cache
    def back(k, acceptable, digit):
        return sum((acceptable >> row[digit] & 1) << i for i, row in enumerate(steps[k]))
    @cache
    def intervals(k, acceptable, initial):
        if k == 6:
            return ((0,0),) if acceptable >> initial & 1 else ()
        a = intervals(k-1, back(k-1, acceptable, 0), initial)
        b = intervals(k-1, back(k-1, acceptable, 1), initial)
        base = 1 << (k-7)
        return merge((*a, *((base + lo,base + hi) for lo,hi in b)))
    initial = []
    for z in range(64):
        state = 0
        for k in range(6):
            state = steps[k][state][z >> k & 1]
        initial.append(state)
    fine = defaultdict(list)
    for (x, residue, high), root in roots.items():
        for z, state in enumerate(initial):
            row = intervals(26, select[root], state)
            fine[x, residue + 16*z].extend((lo+(high<<20),hi+(high<<20)) for lo,hi in row)
    exact = []
    for visible,total in enumerate(totals):
        groups = [[] for _ in range(1024 << visible)]
        for (x,z), row in fine.items():
            groups[1024 * (x % (1 << visible)) + z].extend(row)
        table = [merge(row) for row in groups]
        assert sum(hi-lo+1 for row in table for lo,hi in row) == total
        exact.append(table)
    return totals, exact, [len(stage) for stage in steps] + [len(hist)]


def main():
    totals, tables, sizes = generate()
    unique = {}; rows = []; starts = [0]; ids = []
    for table in tables:
        for row in table:
            if row not in unique:
                unique[row] = len(unique)
                rows.extend(row)
                starts.append(len(rows))
            ids.append(unique[row])
    assert max(ids)<65536 and max(starts)<65536
    path=HERE/'displacement.bin'
    with path.open('wb') as f:
        f.write(struct.pack('<III',len(ids),len(starts),len(rows)))
        f.write(struct.pack(f'<{len(ids)}H',*ids))
        f.write(struct.pack(f'<{len(starts)}H',*starts))
        for lo, hi in rows:
            f.write(struct.pack('<ii',lo,hi))
    data=dict(visible_sizes=totals,mean_checks=[str(Fraction(n,1<<i)) for i,n in enumerate(totals)],
              transfer_sizes=sizes,unique_range_lists=len(unique),unique_list_intervals=len(rows),
              table_bytes=path.stat().st_size,range_histograms=[dict(sorted(Counter(map(len,t)).items())) for t in tables],
              min_delta=min(1024*lo+(i%1024) for i,row in enumerate(tables[0]) for lo,hi in row),
              max_delta=max(1024*hi+(i%1024) for i,row in enumerate(tables[0]) for lo,hi in row))
    (HERE/'displacement.json').write_text(json.dumps(data)+'\n')
    print(json.dumps(data))


if __name__=='__main__':main()
