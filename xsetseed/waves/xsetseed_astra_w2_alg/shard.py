from verify_prefix import *
from common import DATA,generate,params
import json,random
for trial in range(6):
    I=generate(64,trial);n=64;f=5;shift=59;m,a,b=params(n)
    diff,_,_=parameters(n,f)
    center=I['plant']^diff[I['plant']>>shift];start=center-49;stop=center+51
    def F(x):
        w=(x^(x>>a))*0xbf58476d1ce4e5b9&m
        return (w^(w>>b))*0x94d049bb133111eb&m
    ref=[]
    for b0 in range(start,stop):
        for d in diff:
            u=b0^d;z=F(u)|(F((u+0x9e3779b97f4a7c15)&m)<<64)
            if all(((z&r).bit_count()%2)==(I['t']>>j&1) for j,r in enumerate(I['rows'])):ref.append(u)
    R=solve(I,f,start,stop,False)
    assert R['sols']==sorted(ref) and I['plant'] in ref
    print(json.dumps(dict(R,reference=sorted(ref),explicit_seeds=3200)),flush=True)
