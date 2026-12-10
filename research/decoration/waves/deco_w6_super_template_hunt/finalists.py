import argparse
import csv
from pathlib import Path
import subprocess

def rows(mode):
    return [row for p in sorted(Path('.build').glob(mode+'[0-9]*.tsv')) for row in csv.DictReader(p.open(),delimiter='\t')]

def leaders(mode, count):
    entries=rows(mode)
    def order(by):
        return sorted(entries,key=lambda r:(int(r[by]),int(r['size26']),int(r['fossil26'])) ,reverse=True)
    pool=order('size26')[:count]
    if mode=='pure':
        pool+=order('best6')[:max(1,count//2)]
    contained=[r for r in order('size26') if all(int(r['min'+a])//16==int(r['max'+a])//16 for a in 'XZ')]
    pool+=contained[:1]
    if mode=='pure' and contained:pool.append(max(contained,key=lambda r:int(r['best6'])))
    corners=[r for r in order('size26') if len(r['anchorRegion'])==2]
    return {r['decoration']:r for r in pool+corners[:1]}.values()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('manifest',type=Path);p.add_argument('count',type=int)
    p.add_argument('realizations',type=int);args=p.parse_args()
    with args.manifest.open('w') as f:
        print('decoration','mode','world','cx','cz',sep='\t',file=f)
        for mode in ('pure','fossil'):
            for r in leaders(mode,args.count):
                raw=subprocess.check_output(['.build/realize',r['decoration'],mode,str(args.realizations)],text=True)
                for line in raw.splitlines():
                    d,w,x,z=line.split()
                    print(d,mode,w,x,z,sep='\t',file=f)
