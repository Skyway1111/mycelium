"""Validate the public JSON entry point on supplied target rows, including duplicate observations."""
import json
import random
import subprocess
import sys
from verify import HERE,build

def project(rows,l,h):
    return sum((((l&a).bit_count()^(h&b).bit_count())&1)<<i for i,(a,b) in enumerate(rows))
def main():
    n=12;N=1<<n; rng=random.Random(180721); count=0;seeds=0
    for name in ('scalar','retained','independent','joint','jointquot','jointdigitsquot','phase','hull-direct'):
        c=build(n,name);k1,k2=pow(c.I,-1,N),pow(c.J,-1,N)
        def f(u):
            u&=N-1;y=(k1*(u^(u>>6)))&(N-1)
            return k2*(y^(y>>5))&(N-1)
        opt=dict(kind=c.mode,delta=c.delta,ell=c.ell,s=c.s,L=c.L,d=c.den,c=c.c,r=c.r)
        if name.startswith('joint'):opt['merge']=[(4 if name.endswith('quot') else 1),(3 if name.endswith('quot') else 1)]
        if c.mode=='phase':opt.update(taps=c.taps,holes=c.holes,hull='hull' in name)
        # Identity on the left supplies full row rank, even with a zero right half.
        for zero in (False,True):
            rows=[(1<<i,0 if zero else rng.getrandbits(n)) for i in range(n)]
            u=rng.randrange(N);t=project(rows,f(u),f(u+c.G))
            req=dict(n=n,K1=k1,K2=k2,G=c.G,chart=opt,rows=rows,target=t)
            out=subprocess.check_output([sys.executable,'-B',HERE/'solve.py'],input=json.dumps(req),text=True)
            got=sorted(map(int,out.split()));expected=[v for v in range(N) if project(rows,f(v),f(v+c.G))==t]
            assert got==expected,(name,got,expected)
            count+=1;seeds+=len(got)
    c=build(n,'retained');cols=[(1<<i,1<<i) for i in range(n)]
    opt=dict(kind=c.mode,delta=c.delta,ell=c.ell,d=c.den,c=c.c,r=c.r)
    for target,expected in ((0,list(range(N))),(1,[])):
        req=dict(n=n,K1=pow(c.I,-1,N),K2=pow(c.J,-1,N),G=0,chart=opt,rows=cols,target=target)
        got=subprocess.check_output([sys.executable,'-B',HERE/'solve.py'],input=json.dumps(req),text=True)
        assert sorted(map(int,got.split()))==expected
        count+=1;seeds+=len(expected)
    print(f'{count} supplied matrices and targets; {count*N} reference seeds; {seeds} matching seeds')
if __name__=='__main__':main()
