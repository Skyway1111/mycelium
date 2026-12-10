"""Complete CDCL enumeration by independently proving seven-free-bit cubes unsatisfiable."""
import time,sys
from sat import *
def run(n,k):
    qs=families(n,k)['lowH'];m,a,b=parameters(n);rows,pl=make(n);t=synd(pair(pl,n),qs)
    u=z3.BitVec('u',n)
    def f(z):
        y=(z^z3.LShR(z,a))*K1;return (y^z3.LShR(y,b))*K2
    obs=z3.Concat(f(u+G),f(u));eq=[]
    for j,w in enumerate(qs):
        xs=[z3.Extract(i,i,obs) for i in range(2*n) if w>>i&1]
        while len(xs)>1:xs=[x^y for x,y in zip(xs[::2],xs[1::2])]+(xs[-1:] if len(xs)%2 else [])
        eq.append(xs[0]==(t>>j&1))
    z=z3.BitVec('lo',7);seen=set();calls=dec=conf=0;start=time.monotonic()
    for h in range(1<<(n-7)):
        s=z3.SolverFor('QF_BV');sub=z3.Concat(z3.BitVecVal(h,n-7),z)
        s.add(*[z3.simplify(z3.substitute(e,(u,sub))) for e in eq])
        while True:
            calls+=1;status=s.check()
            if status==z3.unsat:break
            assert status==z3.sat
            v=s.model().eval(z,model_completion=True).as_long();x=h*128+v
            assert x not in seen;seen.add(x);s.add(z!=v)
        stats=dict(list(s.statistics()))
        dec+=stats.get('sat decisions',stats.get('decisions',0));conf+=stats.get('sat conflicts',stats.get('conflicts',0))
    sec=time.monotonic()-start
    assert seen=={x for x in range(1<<n) if synd(pair(x,n),qs)==t}
    return dict(n=n,k=k,cubes=1<<(n-7),calls=calls,solutions=len(seen),seconds=sec,decisions=dec,conflicts=conf)
if __name__=='__main__':
    for k in map(int,sys.argv[2:]):print(json.dumps(run(int(sys.argv[1]),k)),flush=True)
