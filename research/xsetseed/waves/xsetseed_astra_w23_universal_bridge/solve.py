"""Read one JSON instance and print its complete increasing list of seeds."""
import argparse
import json
import sys

import folded
import paired
import trace
from primitives import Elim


def solve(spec):
    n=spec['n']
    rows=spec['rows']
    if len(rows)!=n or any(len(row)!=2 or any(not 0<=x<1<<n for x in row) for row in rows):
        raise ValueError("expected n pairs of n-bit row masks")
    cols=[[sum(((row[side]>>i)&1)<<j for j,row in enumerate(rows)) for i in range(n)]
          for side in (0,1)]
    if len(Elim(cols[0]+cols[1]).order)!=n:
        raise ValueError("the combined observation matrix must have full row rank")
    k1,k2,t=spec['K1'],spec['K2'],spec['target']
    if not (k1&1 and k2&1 and 0<=t<1<<n):
        raise ValueError("expected odd multipliers and an n-bit target")
    tail=(*cols,t,[0,0,0])
    kind=spec['kind']
    if kind=='whole':
        return trace.report(n,k1,k2,spec['G'],*tail)
    if kind=='high':
        return paired.stratum(n,k1,k2,spec['G'],spec['m'],*tail)
    if kind=='unit':
        return paired.unit_child(n,spec['d'],spec.get('pin',0),k1,k2,*tail)
    if kind=='folded':
        return folded.report(n,k1,k2,spec['p'],spec['z'],spec['l'],*tail)
    if kind=='unit-band':
        from unit_band import public
        return public(spec)
    raise ValueError(kind)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('file',nargs='?',default='-')
    source=ap.parse_args().file
    with (open(source) if source!='-' else sys.stdin) as f:
        for seed in sorted(solve(json.load(f))):
            print(seed)
