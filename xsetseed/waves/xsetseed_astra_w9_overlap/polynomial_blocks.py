"""Exact signed univariate dictionaries on carry and complete quotient supports."""
from pathlib import Path
import sys

import numpy as np


def dictionary(b):
    powers = np.array([1 << j for j in range(b)], dtype=np.uint16)
    loads = []
    max_bits = 0
    for mask in range(1 << b):
        ones = [j+1 for j in range(b) if mask >> j & 1]
        if not ones:
            loads.append(0)
            continue
        roots = [z for z in range(1,b+1) if z not in ones]
        roots += [a+1 for a,c in zip(ones, ones[1:]) if (c-a) % 2 == 0]
        coeff = [1]
        for z in roots:
            coeff = [v-z*w for v,w in zip([0]+coeff, coeff+[0])]
        def evaluate(z):
            return sum(c*z**j for j,c in enumerate(coeff))
        if evaluate(ones[0]) < 0:
            coeff = [-c for c in coeff]
        for z in range(1,b+1):
            value = evaluate(z)
            assert value >= 0 and (value > 0) == (z in ones)
        assert all(coeff)
        max_bits = max(max_bits, *(abs(c).bit_length() for c in coeff))
        loads.append(len(coeff))
    return powers, np.array(loads, dtype=np.int16), max_bits


def measure(rows, b, state, powers, loads):
    masks = rows.reshape(rows.shape[0], -1, b) @ powers
    counts = loads[masks]
    state[0] = max(state[0], int(counts.sum(axis=1).max()))
    np.maximum(state[1], counts.max(axis=0), out=state[1])


def stats(left, blocks):
    return left, int(blocks.max())


def quotient(n, work):
    dims = {16:(4096,16), 20:(16384,16), 24:(262144,64), 28:(1048576,64)}
    nrows, nc = dims[n]
    for name in ("seed", "cover"):
        for b in (4,8):
            powers, loads, bits = dictionary(b)
            state = [0, np.zeros(nc//b, dtype=np.int16)]
            edges = 0
            with (work / (name+".bin")).open("rb") as f:
                for start in range(0,nrows,4096):
                    batch = min(4096, nrows-start)
                    v = np.fromfile(f, dtype="=u2", count=batch*nc).reshape(batch,nc)>0
                    edges += int(v.sum())
                    measure(v,b,state,powers,loads)
                assert not f.read(1)
            print("quotient",n,name,b,edges,*stats(*state),bits)


def carry():
    for r in range(9,17):
        n = 1 << (r-1)
        for b in (4,8):
            powers, loads, bits = dictionary(b)
            x = np.arange(b)[:,None]
            y = np.arange(n)[None,:]
            zeros = n-1-(x^y)
            good = (zeros & (zeros >> 1)) == 0
            state = [0, np.zeros(n//b,dtype=np.int16)]
            measure(good,b,state,powers,loads)
            # Higher left bits just permute short-key blocks, including
            # which block attains the maximum evaluation-side load.
            print("carry",r,b,int(good[0].sum()),*stats(*state),bits)


if __name__ == "__main__":
    if len(sys.argv)==1:
        carry()
    else:
        quotient(int(sys.argv[1]), Path(sys.argv[2]))
