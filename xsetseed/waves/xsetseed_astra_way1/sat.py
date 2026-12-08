import argparse,itertools,json,time
import z3
from common import instance,linear,K

class Circuit:
    def __init__(self):
        self.n=1
        self.clauses=[[1]]
        self.parities=[]
    def var(self):
        self.n+=1
        return self.n
    def xor(self,bits):
        if len(bits)==1:
            return bits[0]
        z=self.var()
        self.parities.append((list(bits)+[z], False))
        return z
    def maj(self,a,b,c):
        z=self.var()
        for i,j in [(a,b),(b,c),(c,a)]:
            self.clauses.extend([[-i,-j,z],[i,j,-z]])
        return z
    def multiply(self,bits):
        n=len(bits)
        cols=[[bits[i-j] for j in range(i+1) if K>>j&1] for i in range(n)]
        out=[]
        for i,col in enumerate(cols):
            while len(col)>1:
                xs=col[:3]
                del col[:len(xs)]
                col.append(self.xor(xs))
                if i+1<n:
                    cols[i+1].append(self.maj(*(xs+[-1]*(3-len(xs)))))
            out.append(col[0])
        return out
    def build(self,rows,d,t,s):
        n=len(rows)
        y=[self.var() for _ in rows]
        carry=-1
        yh=[]
        for i,v in enumerate(y):
            bit=1 if d>>i&1 else -1
            yh.append(self.xor([v,bit,carry]))
            carry=self.maj(v,bit,carry)
        def f(a):
            return self.multiply([self.xor([v,a[i+s]]) if i+s<n else v for i,v in enumerate(a)])
        l,h=f(y),f(yh)
        for i,row in enumerate(rows):
            self.parities.append(([l[i]]+[v for j,v in enumerate(h) if row>>j&1],bool(t>>i&1)))
        return y
    def cnf_parity(self,bits,val):
        xs=bits[:]
        while len(xs)>2:
            a,b=xs.pop(0),xs.pop(0)
            c=self.var()
            self.clauses.extend([[-a,-b,-c],[a,b,-c],[a,-b,c],[-a,b,c]])
            xs.append(c)
        a,b=xs
        if val:b=-b
        self.clauses.extend([[-a,b],[a,-b]])

def run(n,trial,backend,cap):
    rows,d,t,seed,s=instance(n,trial)
    mask=(1<<n)-1
    start=time.monotonic()
    answers=[]
    if backend=='z3':
        u=z3.BitVec('y',n)
        f=lambda y:(y^z3.LShR(y,s))*K
        l,h=f(u),f(u+d)
        sl=z3.SolverFor('QF_BV')
        for i,row in enumerate(rows):
            bits=[z3.Extract(i,i,l)]+[z3.Extract(j,j,h) for j in range(n) if row>>j&1]
            while len(bits)>1:
                bits=[a^b for a,b in zip(bits[::2],bits[1::2])] + (bits[-1:] if len(bits)%2 else [])
            sl.add(bits[0]==(t>>i&1))
    else:
        c=Circuit()
        ys=c.build(rows,d,t,s)
        if backend=='cadical':
            from pysat.solvers import Cadical195
            for xs,b in c.parities:
                c.cnf_parity(xs,b)
            sl=Cadical195(bootstrap_with=c.clauses)
        else:
            import pycryptosat
            sl=pycryptosat.Solver(threads=1)
            for cl in c.clauses: sl.add_clause(cl)
            for xs,val in c.parities:
                pos=set()
                for x in xs:
                    val ^= x<0
                    pos.symmetric_difference_update([abs(x)])
                sl.add_xor_clause(sorted(pos),bool(val))
    built=time.monotonic()
    checks=[]
    while True:
        if backend=='z3':
            sl.set(timeout=max(1,int(1000*(cap-(time.monotonic()-built)))))
            res=str(sl.check())
            stats=dict(list(sl.statistics()))
            if res=='sat':
                x=sl.model()[u].as_long()
                sl.add(u!=x)
        elif backend=='cadical':
            sl.conf_budget(max(1,int(cap)-sl.accum_stats()['conflicts']))
            sat=sl.solve_limited()
            res={True:'sat',False:'unsat',None:'unknown'}[sat]
            stats=sl.accum_stats()
            if sat:
                m=sl.get_model()
                x=sum(int(m[v-1]>0)<<i for i,v in enumerate(ys))
                sl.add_clause([-v if x>>i&1 else v for i,v in enumerate(ys)])
        else:
            sat,m=sl.solve(time_limit=max(.001,cap-(time.monotonic()-built)))
            res={True:'sat',False:'unsat',None:'unknown'}[sat]
            stats={}
            if sat:
                x=sum(int(m[v])<<i for i,v in enumerate(ys))
                sl.add_clause([-v if x>>i&1 else v for i,v in enumerate(ys)])
        checks.append([res,time.monotonic()-built,{k:v for k,v in stats.items() if 'conflict' in k}])
        if res!='sat':break
        def number_f(y):
            y &= mask
            return K*(y^(y>>s))&mask
        assert number_f(x)^linear(rows,number_f(x+d))==t and x not in answers
        answers.append(x)
    if res=='unsat': assert seed in answers
    return dict(n=n,trial=trial,backend=backend,cap=cap,build_seconds=built-start,solve_seconds=time.monotonic()-built,solutions=answers,checks=checks)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('backend');p.add_argument('n',type=int);p.add_argument('trial',type=int);p.add_argument('cap',type=float)
    a=p.parse_args()
    print(json.dumps(run(a.n,a.trial,a.backend,a.cap)))

