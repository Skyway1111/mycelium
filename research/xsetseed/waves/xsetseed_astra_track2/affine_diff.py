"""Residues allowed by just the observations; independent forward scan for the 24-bit dense example."""
import json
import numpy as np
from model import G,K1,K2,parameters,dense,project

def tables(rows,n):
    return [np.array([project(v<<(8*j),rows) for v in range(256)],dtype='uint64') for j in range((n+7)//8)]
def mul(x,tabs):
    s=np.zeros_like(x)
    for i,z in enumerate(tabs):s^=z[(x>>(8*i))&255]
    return s
def run():
    summary=[]
    for n in (12,16,20,24):
        m,a,b=parameters(n);rows,t=dense(n,0);B=[r&m for r in rows]
        tab=tables(B,n);seen=np.zeros(1<<n,dtype=bool)
        for start in range(0,1<<n,1<<18):
            x=np.arange(start,min(start+(1<<18),1<<n),dtype='uint64')
            y=mul(x,tab)^t;seen[(y-x)&m]=True
        summary.append(dict(n=n,affine_difference_support=int(seen.sum()),total=1<<n))
    sp=json.load(open('observation24.json'));rows=list(map(lambda x:int(x,0),sp['rows']));t=int(sp['target'],0)
    n=24;m,a,b=parameters(n);sl=tables([r&m for r in rows],n);sh=tables([r>>n for r in rows],n)
    ans=[]
    for start in range(0,1<<n,1<<18):
        u=np.arange(start,start+(1<<18),dtype='uint64')
        def mix(v):
            y=(v^(v>>a))*K1&m
            z=(y^(y>>b))*K2&m
            return z^(z>>((31*n+32)//64))
        z=mul(mix(u),sl)^mul(mix((u+G)&m),sh)
        ans.extend(u[z==t].tolist())
    assert ans==json.load(open('observation_answers.json'))[0]['u']
    return dict(affine=summary,verified_24=ans)
if __name__=='__main__':print(json.dumps(run(),indent=1))
