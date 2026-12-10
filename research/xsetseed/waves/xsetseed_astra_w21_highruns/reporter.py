"""Whole-domain listing and independent native-section verification."""
import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import subprocess

from geometry import HERE, choose, physical_passes, w19


def native(n,g,bits,seed,chart,G,k1,k2,passes,rows=()):
    with NamedTemporaryFile(mode='w',dir=HERE) as case:
        print(n,g,bits,seed,chart,G,k1,k2,len(passes),file=case)
        for entry in passes:
            cut,(seen,axes,factors)=entry if len(entry)==2 else (g,entry)
            print(cut,seen,len(axes),file=case)
            for axis in axes:print(*axis,file=case)
            print(len(factors),file=case)
            for spans,tables in factors:
                print(len(spans),*(x for span in spans for x in span),file=case)
                for table in tables:
                    for labels in table:print(len(labels),*labels,file=case)
        for row in rows:print(*row,file=case)
        case.flush()
        out=subprocess.check_output([str(HERE/'native'),case.name],text=True)
    return list(map(int,out.split())) if chart=='file' else out.strip()


def solve(instance,python=False):
    n=instance['n']
    if n<8:raise ValueError('word width must be at least eight')
    N=1<<n
    k1,k2,G=(instance[x]%N for x in ('K1','K2','G'))
    rows=instance['rows']
    if not (k1&k2&1) or len(rows)!=n or any(not (0<=l<N and 0<=r<N and t in (0,1)) for l,r,t in rows):
        raise ValueError('invalid instance')
    if len(w19.Elim([l|(r<<n) for l,r,_ in rows]).pivots)!=n:raise ValueError('matrix lacks full rank')
    sign,g,run,c=choose(n,G)
    parts=physical_passes(n,k1,G,g,run,c,sign)
    if not python and n<=64 and g<=20 and (HERE/'native').is_file():
        return native(n,g,n,0,'file',G,k1,k2,parts,rows)
    return sorted({x for part in parts for x in w19.prefix(n,k1,k2,G,rows,g,part)})


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('instance',type=Path)
    cli.add_argument('--python',action='store_true')
    args=cli.parse_args()
    print(json.dumps(solve(json.loads(args.instance.read_text()),args.python)))
