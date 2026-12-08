"""Exhaust both automata on a small four-symbol process with overlapping intervals."""
from fractions import Fraction as Q
from itertools import product
from pathlib import Path
import subprocess

H=Path(__file__).resolve().parent
patterns={(0,0):(17,60),(0,1,0):(49,100),(1,0):(19,45),(0,0,1):(40,80)}
lines=[]
for word,(price,charge) in patterns.items():
    s=sum((x&1)<<i for i,x in enumerate(word));t=sum((x//2)<<i for i,x in enumerate(word))
    lines.append(f'{len(word)} {s} {t} {price} {charge}\n')
data=''.join(lines)
def result(program,*args):
    out=subprocess.check_output([str(H/'tmp'/program),*map(str,args)],input=data,text=True)
    return list(map(int,out.splitlines()[-1].split(',')))
h=7;n=4**h;value=bills=0
for word in product(range(4),repeat=h):
    d=[0];spent=0
    for j in range(1,h+1):
        options=[(d[-1],0)]+[(d[j-len(w)]+p,c) for w,(p,c) in patterns.items() if len(w)<=j and word[j-len(w):j]==w]
        gain,cost=max(options,key=lambda x:(x[0],-x[1]))
        d.append(gain);spent+=cost
    value+=d[-1];bills+=spent
_,_,_,_,scale,V,_,_,C=result('renewal',h,100000,1)
assert Q(V,scale)<=Q(value,n)<=Q(V,scale)+Q(h,scale)
assert Q(C,scale)-Q(h,scale)<=Q(bills,n)<=Q(C,scale)
maxwidth=3;ticks=256;sum0=0
for word in product(range(4),repeat=2*maxwidth-1):
    costs=[0]
    for w,(p,c) in patterns.items():
        for j in range(max(0,maxwidth-len(w)),maxwidth):
            if word[j:j+len(w)]==w:costs.append((p*ticks+len(w)-1)//len(w))
    sum0+=max(costs)
l,s,n,v,_=result('ceiling',ticks)
assert (l,s,n,v)==(maxwidth,ticks,4**(2*maxwidth-1),sum0)
print('16,384 scheduling words and 1,024 centered words matched exact enumeration')
