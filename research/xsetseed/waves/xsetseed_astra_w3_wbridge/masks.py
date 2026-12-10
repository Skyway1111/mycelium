import json,subprocess,sys,random
from pathlib import Path
def family(n):
    prev=next(r for r in json.load(open('mask_seeds.json')) if r['n']==n)
    w=tuple(int(prev[k],16) for k in ('left','right'));b=(27*n+32)//64
    idx=sorted(range(n),key=lambda i:(i%b,i))
    close=lambda p:sum(1<<j for j in idx[:p])
    masks={w};rng=random.Random(18012+n)
    for d in (0,1,2):
        for off in range(-3,4):
            l=(n+d)//2+off;h=n+d-l
            masks.add((close(l),close(h)))
    # All additions near each incumbent boundary, including high-y bits.
    for side in (0,1):
        x=w[side];boundary=[i for i in range(n) if x>>i&1]
        outside=sorted((i for i in range(n) if not x>>i&1),key=lambda i:min(abs(i-j) for j in boundary))
        for j in outside[:4]:
            z=list(w);z[side]|=1<<j;masks.add(tuple(z))
            for side2 in (0,1):
                y=z[side2]
                avail=[i for i in range(n) if w[side2]>>i&1]
                i=min(avail,key=lambda i:min((abs(i-j),abs(i-j-b),abs(i-j+b))))
                z2=z.copy();z2[side2]^=1<<i;masks.add(tuple(z2))
                j2=next(i for i in range(n-1,-1,-1) if not y>>i&1)
                z2=z.copy();z2[side2]|=1<<j2;masks.add(tuple(z2))
    return sorted(masks)
if __name__=='__main__':
    n=int(sys.argv[1]);masks=family(n)
    with open(f'masks{n}.csv','w') as f:
        f.write('n,left,right,occupied\n');f.flush()
        subprocess.run(['./masks',str(n)],input=''.join(f'{l} {r}\n' for l,r in masks),text=True,stdout=f,check=True)
