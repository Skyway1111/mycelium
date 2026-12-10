"""Exact rational polyhedral optimization for equally spaced congruence taps."""
from fractions import Fraction as F
from itertools import combinations
from math import gcd,lcm
from functools import reduce

def ev(f,p): return f[0]+f[1]*p[0]+f[2]*p[1]
def sub(f,g):return tuple(a-b for a,b in zip(f,g))
def add(f,g):return tuple(a+b for a,b in zip(f,g))
def scale(f,x):return tuple(a*x for a in f)
def clip(poly,line):
    out=[]
    for a,b in zip(poly,poly[1:]+poly[:1]):
        u,v=ev(line,a),ev(line,b)
        if u>=0:out.append(a)
        if u*v<0:out.append(tuple((v*i-u*j)/(v-u) for i,j in zip(a,b)))
    return out
def representative(line):
    den=lcm(*(x.denominator for x in line))
    t=[int(x*den) for x in line]
    g=reduce(gcd,t)
    if not g: return None
    if next(x for x in t if x)<0:g=-g
    return tuple(F(x//g) for x in t)
def optimum(m):
    d=F(54,m); zero=(F(0),F(0),F(0)); end=(F(64),F(0),F(0))
    intervals=[]
    for shift in (0,27,54):
        for j in range(m):
            lo=(10+j*d-shift,F(-1),F(0));hi=add(lo,(0,0,1))
            intervals.append((lo,hi))
        intervals.append(((F(64-shift),F(-1),F(0)),(F(64-shift),F(0),F(0))))
    rect=[(F(0),F(0)),(F(15,2),F(0)),(F(15,2),F(45,2*m)),(F(0),F(45,2*m))]
    points={zero,end}|{p for t in intervals for p in t}
    lines=set()
    for a,b in combinations(points,2):
        line=representative(sub(a,b))
        if line and min(ev(line,p) for p in rect)<0<max(ev(line,p) for p in rect): lines.add(line)
    cells=[rect]
    for line in sorted(lines):
        new=[]
        for poly in cells:
            vals=[ev(line,p) for p in poly]
            if min(vals)<0<max(vals):
                new.extend([clip(poly,line),clip(poly,scale(line,-1))])
            else:new.append(poly)
        cells=new
    best=(F(-1),None)
    for poly in cells:
        pt=tuple(sum(x[j] for x in poly)/len(poly) for j in range(2))
        key=lambda f:ev(f,pt)
        pieces=sorted([(max(lo,zero,key=key),min(hi,end,key=key)) for lo,hi in intervals if key(hi)>0 and key(lo)<64],key=lambda t:key(t[0]))
        e=zero;last=zero
        for lo,hi in pieces:
            lo=max(lo,last,key=key)
            if key(hi)>key(lo):e=add(e,sub(hi,lo));last=hi
        u=(F(-15,2*m),F(1,m),F(1))
        v=scale(sub((F(45,2),0,0),e),F(1,2*m))
        spread=sub(u,v)
        for p in poly+clip(poly,spread):
            h=min(ev(u,p),ev(v,p))
            if h>best[0]:best=(h,p)
    return best
if __name__=='__main__':
    print('m,delta,ell,max_height,balanced_height,height_gap,determinant_gap')
    for m in range(2,9):
        h,(delta,ell)=optimum(m); balanced=F(54,m+1)
        print(*[m,delta,ell,h,balanced,balanced-h,54-(m+1)*h],sep=',')
