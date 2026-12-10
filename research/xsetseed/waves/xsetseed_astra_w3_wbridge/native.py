"""Reproducible randomized exact sections for asymmetric coordinate masks."""
from pathlib import Path
import random,subprocess,csv,sys
from itertools import product
def windows(low,mid,high):
    return (1<<low)-1|((1<<mid)-1)<<27|((1<<high)-1)<<(64-high)
def closed(k):
    return windows(k,k,min(k,10))
def chain(p):
    j=sorted(range(64),key=lambda i:(i%27,i))
    return sum(1<<i for i in j[:p])
def candidates():
    pairs=set()
    for d in (0,1,2):
        for l in (32+(d+1)//2,33,34,35,36):
            h=64+d-l
            if l<h:continue
            for i,j in ((0,0),(1,0),(0,1),(-1,0),(0,-1)):
                def cut(p,offset):
                    m=chain(p);low=(m^(m+1)).bit_length()-1
                    mid=p-10-low
                    return windows(low+offset,mid-offset,10)
                pairs.add((cut(l,i),cut(h,j)))
    return sorted(pairs)
def measure(pairs,reps,name,seed):
    rng=random.Random(seed)
    with open(name,'w',buffering=1) as out:
        out.write('left,right,d,anchor,tag,keep,occupied,fraction\n')
        proc=subprocess.Popen(['./native_ext','64'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
        for _ in range(reps):
            for l,h in pairs:
                keep=18;anchor=rng.getrandbits(l.bit_count());tag=rng.getrandbits(h.bit_count()-keep)
                proc.stdin.write(f'1 {l} {h} {anchor} {keep} {tag}\n');proc.stdin.flush()
                v=proc.stdout.readline().split(',');occ=int(v[8]);d=l.bit_count()+h.bit_count()-64
                out.write(f'{l:#018x},{h:#018x},{d},{anchor},{tag},{keep},{occ},{occ*2**(d-keep)}\n')
        proc.stdin.close();assert proc.wait()==0
if __name__=='__main__':
    if sys.argv[1]=='pilot':measure(candidates(),1,'native_pilot.csv',7633)
    else:
        rows=list(csv.DictReader(open('native_pilot.csv')))
        # Independently confirm candidates, including the Wave 2C reference.
        pairs={(chain(32),chain(32))}
        for d in (0,1,2):
            best=sorted((r for r in rows if int(r['d'])==d),key=lambda r:float(r['fraction']))[:2]
            pairs.update((int(r['left'],16),int(r['right'],16)) for r in best)
        measure(sorted(pairs),int(sys.argv[2]),'native_holdout.csv',108963)
