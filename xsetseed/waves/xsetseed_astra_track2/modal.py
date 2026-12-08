"""Conditional differential-linear probes in a full-width maximum-mass modular class."""
import collections,json,math,random
from model import K1,dense,pair,project,pivots
from conditioned import Conditional
n=64;m=(1<<n)-1
d=json.load(open('modular64.json'));dy=d['mode_D']*K1&m
c=Conditional(n,dy);assert c.mass==d['max_frequency']
rng=random.Random(4950931);rows,_=dense(64,1)
N=16384;ones=[0]*n;v=[];d2=[];dw=[];xx=[]
for i in range(N):
    u=c.draw(rng);y,z,w,h,x,hi=pair(u,n)
    assert (z-y)&m==dy
    zpair=x|hi<<n
    s=project(zpair,rows)
    for j in range(n):ones[j]+=s>>j&1
    v.append(zpair);d2.append((h-z)-(w-y));dw.append((h-w)&m);xx.append(x^hi)
print(json.dumps(dict(n=n,delta=hex(dy),D=hex(d['mode_D']),mass=c.mass,N=N,ones=ones,
                      max_abs_correlation=max(abs(2*j-N)/N for j in ones),
                      simultaneous_99pct_radius=math.sqrt(2*math.log(2*n/.01)/N),
                      pair_affine_rank=len(pivots(z^v[0] for z in v)),
                      d2_range=[min(d2),max(d2)],unique_d2=len(set(d2)),unique_xx=len(set(xx))),indent=1))
