import itertools,json,random,sys,time
import numpy as np
from structure import Model,U
def bits(a):
    return int.from_bytes(np.packbits(a.astype(np.uint8),bitorder='little').tobytes(),'little')
def reduce(p,x):
    while x:
        k=x.bit_length()-1
        if k not in p:break
        x^=p[k]
    return x
def add(p,x):
    x=reduce(p,x)
    if x:p[x.bit_length()-1]=x
def check(m,fix,h,maxdeg,linear_test):
    n=m.n
    z=np.arange(1<<h,dtype=U)
    ys=U(fix)|(z<<(n-h))
    g=m.syndrome(ys)^U(m.t)
    eq=[bits((g>>i)&1) for i in range(n)]
    mon=[bits((z>>i)&1) for i in range(h)]
    one=(1<<(1<<h))-1;p={}
    out=[]
    start=time.monotonic()
    for degree in range(maxdeg+1):
        for idx in itertools.combinations(range(h),degree):
            q=one
            for i in idx:q&=mon[i]
            for e in eq:add(p,q&e)
        r={'multiplier_degree':degree,'rank':len(p),'refuted':reduce(p,one)==0,'seconds':time.monotonic()-start}
        if linear_test:
            q=p.copy()
            for row in [one,*mon]:add(q,row)
            r['affine_consequence_dimension']=len(p)+1+h-len(q)
        out.append(r)
    sol=int((g==0).sum())
    assert all(not v['refuted'] for v in out) or not sol
    return dict(n=n,free=h,low_prefix=hex(fix),solutions=sol,levels=out)
if __name__=='__main__':
    for ns in sys.argv[1:]:
        n=int(ns);m=Model(n)
        if n<=20:print(json.dumps(check(m,0,n,1,True)),flush=True)
        rng=random.Random(164+n)
        for h in [6,8,10,12]:
            if h>=n:continue
            for _ in range(8):
                print(json.dumps(check(m,rng.getrandbits(n-h),h,2,False)),flush=True)

