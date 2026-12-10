from decision import *
import subprocess,sys
from pathlib import Path

def go(n,c,r,limit):
    s=syndrome(Mixer(n),np.arange(1<<n,dtype=U),rows(n))
    f=(((s^s[len(s)//3])&((1<<c)-1))==0).astype(np.uint8)
    models=np.flatnonzero(f).astype(np.uint32)
    inp=f'{n} {len(models)}\n'+' '.join(map(str,models))
    z=json.loads(subprocess.check_output(['./critical',str(r),str(limit)],input=inp,text=True))
    for what,j in [('B',0),('Z',1)]:
        lower,S,i=z[what]; outside=[v for v in range(n) if not S>>v&1];inside=[v for v in range(n) if S>>v&1 and v!=i]
        B,Z=edgevals(f,models,n,S)
        assert (B if j==0 else Z)[i]==lower
        order=outside+[i]+inside
        upper=max(fixed(f,models,n,order)[j])
        z[what+'_order']=order;z[what+'_upper']=upper
        z[what+'_optimal']=lower if not limit and upper==lower else None
    if not limit: save(f'critical_{n}_{c}',z)
    print(z,flush=True)
if __name__=='__main__':go(*map(int,sys.argv[1:]))

