"""Long/short raw-coordinate cuts, optimizing both chain ordering and high-bit windows."""
import csv,random,subprocess
from native import chain
def choices(p):
    h=(1<<64)-1
    orders=[list(range(64)),list(range(63,-1,-1)),sorted(range(64),key=lambda i:(i%27,i)),
            sorted(range(64),key=lambda i:((i%27-10)%27,i)),sorted(range(64),key=lambda i:(-(i%27),-i))]
    out={sum(1<<i for i in idx[:p]) for idx in orders}
    for low in (p//4,p//2):
        out.add((1<<low)-1|((1<<(p-low))-1)<<(64-p+low))
    return sorted(out)
def evaluate(pairs,reps,name,seed):
    rng=random.Random(seed)
    with open(name,'w',buffering=1) as out:
        out.write('left,right,d,anchor,tag,keep,occupied,fraction\n')
        proc=subprocess.Popen(['./native_ext','64'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
        for _ in range(reps):
            for l,h in pairs:
                d=l.bit_count()+h.bit_count()-64;keep=min(16,64-l.bit_count(),h.bit_count())
                anchor=rng.getrandbits(l.bit_count());tag=rng.getrandbits(h.bit_count()-keep)
                proc.stdin.write(f'1 {l} {h} {anchor} {keep} {tag}\n');proc.stdin.flush()
                occ=int(proc.stdout.readline().split(',')[8])
                out.write(f'{l:#018x},{h:#018x},{d},{anchor},{tag},{keep},{occ},{occ*2**(d-keep)}\n')
        proc.stdin.close();assert proc.wait()==0
if __name__=='__main__':
    pairs=[(l,h) for p in (36,38,40,42,44,46,48,50,52) for d in (0,1,2)
           for l in choices(p) for h in choices(64+d-p)]
    evaluate(pairs,1,'skew_pilot.csv',327811)
    rows=list(csv.DictReader(open('skew_pilot.csv')))
    best=[]
    for d in (0,1,2):
        s=sorted((v for v in rows if int(v['d'])==d),key=lambda v:float(v['fraction']))[:3]
        best.extend((int(v['left'],16),int(v['right'],16)) for v in s)
    evaluate(best,36,'skew_holdout.csv',918263)
