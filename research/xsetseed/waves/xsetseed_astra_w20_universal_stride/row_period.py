"""All-length singleton-marker lower bounds on specific periodic lane pairs."""
from functools import cache
from math import lcm
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'xsetseed_astra_w19_rectjoin'))
from markers import transitions

def front(p,q,L,off=0):
    old=[(0,)+(1,)*15]
    for j in reversed(range(off,off+L)):
        tr=transitions(int(p[j%len(p)]),int(q[j%len(q)]));rows=[]
        for u in old:
            for x in (0,1):
                v=tuple(u[r[2*x]]+u[r[2*x+1]] for r in tr)
                if any(all(a<=b for a,b in zip(w,v)) for w in rows):continue
                rows=[w for w in rows if not all(a<=b for a,b in zip(v,w))];rows.append(v)
        old=rows
    return min(u[15] for u in old),min(min(u[1<<c] for c in range(4)) for u in old)

def proof(p,q):
    period=lcm(len(p),len(q));best=None
    for B in range(period,64,period):
        D=min(front(p,q,B,phase)[1] for phase in range(period))
        if D**5 >= 4**B:
            # Put the residual prefix first using free entries; then append B-blocks.
            small=min((Q0**5*4**(B-r) for r in range(B) for phase in range(period) for Q0 in [front(p,q,r,phase)[0]]))
            if small>=4**B:best=(B,D);break
    print(p,q,period,best,flush=True)

if __name__=='__main__':
    for p,q in [('001','010'),('01','001'),('0','01'),('0001','0010')]:proof(p,q)
