import csv
from pathlib import Path
import subprocess
from finalists import rows,leaders

def tsv(path):
    return list(csv.DictReader(Path(path).open(),delimiter='\t'))

def prepare():
    tested=set()
    for name in ('early','mid','deep','late','fossil_final','floor','new_peak'):
        file=Path('results')/(name+'.tsv')
        if file.exists():
            tested.update((r['world'],r['cx'],r['cz']) for r in tsv(file))
    pure=rows('pure')
    choices={r['decoration']:r for r in leaders('pure',3)}
    for area in ('edge','interior'):
        best=max((r for r in pure if r['anchorRegion']==area),key=lambda r:int(r['size26']))
        choices[best['decoration']]=best
    for r in pure:
        if int(r['size26'])>=60:choices[r['decoration']]=r
    with open('results/pure_final.tsv','w') as f:
        print('decoration','mode','world','cx','cz',sep='\t',file=f)
        for d in choices:
            for line in subprocess.check_output(['.build/realize',d,'pure','4'],text=True).splitlines():
                d,w,x,z=line.split()
                if (w,x,z) not in tested:print(d,'pure',w,x,z,sep='\t',file=f)
if __name__=='__main__':prepare()
