"""Z3 model blocking on a full domain or a seven-free-bit slice of raw u."""
import argparse, sys, time
from design import *
try:
    import z3
except ImportError:
    sys.path.insert(0,str(ROOT.parent/'xsetseed_astra_track2'/'deps'))
    import z3

def experiment(n,kind,k,sliced,cap):
    qs=families(n,k)[kind];_,u0=make(n);m,a,b=parameters(n)
    t=synd(pair(u0,n),qs)
    u=z3.BitVec('u',n)
    def f(z):
        y=(z^z3.LShR(z,a))*K1
        return (y^z3.LShR(y,b))*K2
    obs=z3.Concat(f(u+G),f(u))
    s=z3.SolverFor('QF_BV')
    for j,w in enumerate(qs):
        terms=[z3.Extract(i,i,obs) for i in range(2*n) if w>>i&1]
        while len(terms)>1:
            terms=[x^y for x,y in zip(terms[::2],terms[1::2])]+(terms[-1:] if len(terms)%2 else [])
        s.add(terms[0]==(t>>j&1))
    if sliced:s.add(z3.Extract(n-1,7,u)==u0>>7)
    start=time.perf_counter();seen=set()
    while True:
        seconds=cap-(time.perf_counter()-start)
        if seconds<=0:status='deadline';break
        s.set(timeout=max(1,int(1000*seconds)))
        status=str(s.check())
        if status!='sat':break
        val=s.model()[u].as_long()
        assert val not in seen and synd(pair(val,n),qs)==t
        seen.add(val);s.add(u!=val)
    elapsed=time.perf_counter()-start
    if status=='unsat' and (n<=16 or sliced):
        domain=range((u0>>7)<<7,((u0>>7)+1)<<7) if sliced else range(1<<n)
        assert seen=={v for v in domain if synd(pair(v,n),qs)==t}
    return dict(n=n,kind=kind,k=k,sliced=sliced,cap=cap,seconds=elapsed,status=status,count=len(seen),
                stats=dict(list(s.statistics())),version=z3.get_version_string())
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('n',type=int);p.add_argument('kind');p.add_argument('sliced',type=int);p.add_argument('cap',type=float);p.add_argument('--k',nargs='*',type=int,default=KS);a=p.parse_args()
    for k in a.k:print(json.dumps(experiment(a.n,a.kind,k,bool(a.sliced),a.cap)),flush=True)
