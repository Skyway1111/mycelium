from fractions import Fraction
from pathlib import Path
import json,math
def step(st,g,h):
    out=[0]*4
    for s in range(4):
        if not (st>>s)&1:continue
        c,d=divmod(s,2)
        for x in (0,1):
            for y in (0,1):
                v=x^y
                tag=v|((v^g^h^c^d)<<1)
                out[tag]|=1<<(2*((x+g+c)//2)+(y+h+d)//2)
    return out
def T(v):return [max(sum(v[q] for q in step(st,g,h)) for g in (0,1) for h in (0,1)) for st in range(16)]
v=[0]+[1]*15
for _ in range(32):v=T(v)
w=T(v);ratio=max(Fraction(w[i],v[i]) for i in range(1,16))
a,b=30/64,27/64;t=1-2*a;p=(1+a)/2
x=math.log2(ratio)
out=dict(weights=v,num=ratio.numerator,den=ratio.denominator,ratio=float(ratio),log2=x,
         coord_beta=1-(b-1/4)*(2-x),linear_beta=p+(x-1)*t,
         lattice_beta=1-a/4)
Path('uniform.json').write_text(json.dumps(out,indent=1)+'\n')
print(out)
