"""Count the cut-six byte-shuffle kernel and compare its native sections to the word index."""
from fractions import Fraction as Q
from pathlib import Path
import argparse
import csv
import subprocess

HERE=Path(__file__).resolve().parent

def write_rows(path,rows):
    with path.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

def main():
    with (HERE/'work.csv').open() as f:
        grid=next(r for r in csv.DictReader(f) if (r['k'],r['bins'])==('6','16'))
    checks=Q(grid['joint_checks'])
    work=[]
    for c in range(7):
        tiles=1<<(52+c)
        h=1<<(6-c)
        posts=2*tiles*h
        batches=tiles*h if h>1 else 0
        singleton=tiles if h==1 else 0
        vector_loads=4*tiles if batches else 0
        row_loads=2*batches
        # Four vector operations, one mask extraction, and two broadcasts per batch.
        # The singleton path uses two one-byte lookups, two bit tests and one Boolean AND.
        lane_steps=2*checks/(1<<c) if batches else 0
        units=posts+checks+vector_loads+row_loads+5*batches+5*singleton+lane_steps
        work.append(dict(shared=c,left_per_tile=h,tiles=tiles,unary=posts,left_vector_loads=vector_loads,
                         table_row_loads=row_loads,vector_batches=batches,singleton_pairs=singleton,
                         mean_complete_checks=checks,mean_lane_steps=lane_steps,units=units,
                         table_read_bytes=32*row_loads+2*singleton,left_store_bytes=4*tiles*h,
                         left_read_bytes=64*vector_loads+4*singleton))
    write_rows(HERE/'shuffle-work.csv',work)

    fields='family shared oracle_points tiles unary left_vector_loads table_row_loads vector_batches singleton_pairs complete_checks solutions search_ns oracle_ns'.split()
    cuts=[]
    for mode in ('audit','overlaps'):
        output=subprocess.check_output([HERE/'word','shuffle-'+mode,'6','16'],text=True)
        old=subprocess.check_output([HERE/'word',mode,'6','16'],text=True)
        for line,ref in zip(output.splitlines(),old.splitlines(),strict=True):
            row=dict(zip(fields,map(int,line.split(',')),strict=True))
            reference=list(map(int,ref.split(',')))
            for key,pos in [('family',2),('shared',3),('oracle_points',4),('unary',5),('complete_checks',8),('solutions',9)]:
                assert row[key]==reference[pos]
            full=work[row['shared']]
            for key in ['unary','tiles','left_vector_loads','table_row_loads','vector_batches','singleton_pairs']:
                assert row[key]*(1<<64)==full[key]*row['oracle_points']
            cuts.append(dict(suite=mode,**row,word_ns=reference[14]))
    write_rows(HERE/'shuffle-slices.csv',cuts)

def benchmark():
    rows=[]
    for rep in range(9):
        methods=['shuffle-audit','audit'] if rep%2==0 else ['audit','shuffle-audit']
        cases={}
        for method in methods:
            result=subprocess.check_output([HERE/'word',method,'6','16'],text=True)
            cases[method]=[list(map(int,line.split(','))) for line in result.splitlines()]
        for sh,word in zip(cases['shuffle-audit'],cases['audit'],strict=True):
            assert (sh[0],sh[1],sh[9],sh[10])==(word[2],word[3],word[8],word[9])
            rows.append(dict(repetition=rep,first=methods[0],family=sh[0],shared=sh[1],
                             points=sh[2],checks=sh[9],solutions=sh[10],shuffle_ns=sh[11],word_ns=word[14]))
    write_rows(HERE/'shuffle-bench.csv',rows)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--bench',action='store_true')
    if parser.parse_args().bench:benchmark()
    else:main()
