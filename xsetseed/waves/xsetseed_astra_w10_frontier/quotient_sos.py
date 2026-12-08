"""Optimize positive integer polynomials in a dyadic short-key tag on every census row."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
CENSUS = HERE.parent / 'xsetseed_astra_w7_signed' / 'census.cpp'


def root_degree(roots, size):
    # Each interior run must have even total multiplicity to preserve the outside sign.
    degree = roots.bit_count()
    j = 0
    while j < size:
        if not (roots >> j & 1):
            j += 1
            continue
        start = j
        while j < size and roots >> j & 1:
            j += 1
        degree += int(start > 0 and j < size and (j-start) % 2 != 0)
    return degree


def tables(size):
    count = 1 << size
    roots = range(count)
    degree = np.fromiter((root_degree(v, size) for v in roots), dtype=np.int16, count=count)
    cardinality = np.fromiter((v.bit_count() for v in roots), dtype=np.int16, count=count)
    best = np.where(degree[:, None] <= np.array([3, 4, 5]), cardinality[:, None], 0)
    for i in range(size):
        pairs = best.reshape(-1, 2, 1 << i, 3)
        np.maximum(pairs[:, 1], pairs[:, 0], out=pairs[:, 1])
    if size <= 8:
        for missing in roots:
            choices = [z for z in roots if z & ~missing == 0]
            assert best[missing].tolist() == [max(z.bit_count() for z in choices if degree[z] < s)
                                               for s in (4, 5, 6)]
    return best


def experiment(path, b, c, lookup):
    configs = [(g, end) for g in lookup if g <= c for end in ('high', 'low')]
    removed = np.zeros((len(configs), 3), dtype=np.int64)
    edges = 0
    with path.open('rb') as f:
        for start in range(0, b, 4096):
            n = min(b-start, 4096)
            active = np.fromfile(f, dtype='=u2', count=n*c).reshape(n, c) != 0
            edges += int(active.sum())
            for i, (g, end) in enumerate(configs):
                groups = (active.reshape(n, g, -1).any(axis=2) if end == 'high'
                          else active.reshape(n, -1, g).any(axis=1))
                missing = (~groups).astype(np.uint32) @ (1 << np.arange(g, dtype=np.uint32))
                removed[i] += (c // g) * lookup[g][missing].sum(axis=0)
        assert not f.read(1)
    counts = b*c - removed
    assert edges <= counts.min() and edges*8 > b*c
    return edges, [(configs[j], int(counts[j, i])) for i, j in enumerate(counts.argmin(axis=0))]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('widths', nargs='*', type=int, default=[16, 20, 24, 28], choices=None)
    args = parser.parse_args()
    cache = {g: tables(g) for g in (2, 4, 8, 16)}
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        work = Path(tmp)
        env = dict(os.environ, TMPDIR=tmp)
        subprocess.run(['g++', '-std=c++20', '-O3', str(CENSUS), '-o', str(work/'census')],
                       cwd=work, env=env, check=True)
        for width in args.widths:
            if width not in (16, 20, 24, 28):
                raise ValueError('widths must use the audited quotient cuts')
            dims = subprocess.check_output([str(work/'census'), str(width)], cwd=work, text=True)
            b, c = map(int, dims.split())
            for name in ('seed', 'cover'):
                edges, answers = experiment(work/(name+'.bin'), b, c, cache)
                best = ' '.join(f'{count}@{g}{end[0]}' for (g, end), count in answers)
                print(width, name, b*c, edges, best, flush=True)
