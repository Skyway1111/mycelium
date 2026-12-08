"""Exhaustive physical-seed, attainable-prefix and relaxed cover censuses."""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np


def rank_integer(gram):
    a = [[int(x) for x in row] for row in gram]
    n, prev, rank = len(a), 1, 0
    for k in range(n):
        j = next((j for j in range(k,n) if a[j][j]), None)
        if j is None:
            assert all(a[i][j] == 0 for i in range(k,n) for j in range(k,n))
            break
        if k != j:
            a[k], a[j] = a[j], a[k]
            for row in a:
                row[k], row[j] = row[j], row[k]
        pivot = a[k][k]
        assert pivot > 0
        for i in range(k+1,n):
            for j in range(i,n):
                v, rem = divmod(a[i][j]*pivot-a[i][k]*a[k][j],prev)
                assert not rem
                a[i][j] = a[j][i] = v
        rank += 1
        prev = pivot
    return rank


def tree_steps(width):
    half = width // 2
    while half:
        yield half
        half //= 2


def prefix_coefficients(w):
    """Own slot i>0 labels the dyadic interval starting at i of length lowbit(i)."""
    coef = w.astype(np.int32)
    for half in tree_steps(w.shape[1]):
        coef[:,half::2*half] -= w[:,::2*half]
    return coef


def census(n, dest):
    B, C = map(int, subprocess.check_output(['./census',str(n)]).split())
    known = {16:18372,20:143889,24:4909842,28:33243931}
    result = dict(n=n, B=B, C=C)
    matrices = {k:np.memmap(k+'.bin', dtype=np.uint16, mode='r', shape=(B,C))
                for k in ('seed','raw','cover')}
    short = np.fromfile('short_keys.bin',dtype=np.uint16)
    pre = np.fromfile('pre.bin',dtype=np.uint16).reshape(128,-1)
    coef = prefix_coefficients(pre)
    agg = np.eye(C, dtype=np.int32)[short]
    for half in reversed(list(tree_steps(len(short)))):
        agg[::2*half] += agg[half::2*half]
    # The start of each subtree stores the incidence vector of its constituent leaves.
    assert np.array_equal(coef @ agg, matrices['cover'][:128])
    result['preprojection_tree'] = dict(rows=128, Umax=int((coef!=0).sum(1).max()),
                                         Vmax=int((agg!=0).sum(0).max()))
    for kind, rows in matrices.items():
        gram = np.zeros((C,C), dtype=np.float64)
        edges = mass = maxval = maxrow2 = maxcoef = totalcoef = 0
        colsum = np.zeros(C,dtype=np.int64)
        for j in range(0,B,4096):
            block = rows[j:j+4096]
            w = block.astype(float)
            assert B*int(block.max())**2 < 2**53
            gram += w.T @ w
            nonzero = np.count_nonzero(block,axis=1)
            edges += int(nonzero.sum())
            mass += int(block.sum(dtype=np.int64))
            maxval = max(maxval,int(block.max()))
            maxrow2 = max(maxrow2,int(np.max((w*w).sum(1))))
            count = prefix_coefficients(block)
            load = np.count_nonzero(count,axis=1)
            maxcoef = max(maxcoef,int(load.max()))
            totalcoef += int(load.sum())
            for half in tree_steps(C):
                count[:,half::2*half] += count[:,::2*half]
            assert np.array_equal(count,block)
            colsum = colsum + block.sum(axis=0,dtype=np.int64)
            if kind == 'seed':
                assert np.all(block.sum(1) == (1<<n)//B)
        assert mass == int(colsum.sum())
        ig = gram.astype(np.int64)
        assert np.array_equal(ig,gram)
        rank = rank_integer(ig)
        sig = np.sqrt(np.maximum(0,np.linalg.eigvalsh(gram)[::-1][:rank]))
        nuc = float(sum(sig))
        if kind == 'seed':
            assert mass == (1<<n) and edges == known[n]
            assert np.all(colsum == (1<<n)//C)
            # Short vertices adjacent to a common long vertex. Every long row is nonempty.
            live = {0}
            while True:
                nxt = set(np.where(ig[list(live)].sum(0)>0)[0])
                if nxt == live:
                    break
                live = nxt
            assert len(live) == C and edges*8 > B*C
        if kind == 'raw':
            assert edges == known[n]
        result[kind] = dict(mass=mass, edges=edges, rank=rank, singular=sig.tolist(),
                            nuclear=nuc, gamma_lower=max(maxval, nuc/(B*C)**0.5),
                            gamma_upper_squared=maxrow2, maxentry=maxval,
                            tree_Umax=maxcoef, tree_Unnz=totalcoef,
                            tree_Vmax=1+(C.bit_length()-1))
        with (dest/f'gram_{n}_{kind}.json').open('w') as f:
            json.dump(ig.tolist(),f,separators=(',',':'))
    for x in ('seed','raw','cover','pre','short_keys'):
        Path(x+'.bin').unlink()
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('width',nargs='+',type=int,choices=[16,20,24,28])
    args = parser.parse_args()
    dest = Path('data')
    dest.mkdir(exist_ok=True)
    for n in args.width:
        result = census(n,dest)
        (dest/f'census_{n}.json').write_text(json.dumps(result,indent=2)+'\n')
        print(n,[(k,result[k]['rank'],result[k]['edges']) for k in ('seed','raw','cover')],flush=True)
