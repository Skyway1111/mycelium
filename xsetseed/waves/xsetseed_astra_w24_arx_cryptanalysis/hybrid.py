from functools import lru_cache
from random import Random
from time import monotonic
import argparse
from pycryptosat import Solver
from proofs import G, K1, K2, registers, invert, shifts

class Circuit:
    def __init__(self):
        self.s=Solver(threads=1)
        self.count=1
        self.s.add_clause([1])
    def var(self):
        self.count+=1
        return self.count
    def xor(self, *args):
        rhs=sum(z<0 for z in args)&1
        alive=set()
        for z in args:
            if abs(z)!=1:
                alive.symmetric_difference_update((abs(z),))
            else: rhs^=1
        if not alive: return 1 if rhs else -1
        if len(alive)==1:
            z=next(iter(alive))
            return -z if rhs else z
        y=self.var();self.s.add_xor_clause(sorted(alive)+[y],bool(rhs))
        return y
    def majority(self,a,b,c):
        for x,y,z in [(a,b,c),(a,c,b),(b,c,a)]:
            if x==y: return x
            if x==-y: return z
        d=self.var()
        for x,y in [(a,b),(a,c),(b,c)]:
            self.s.add_clause([-x,-y,d]);self.s.add_clause([x,y,-d])
        return d
    def multiply(self,x,k):
        n=len(x); cols=[[] for i in x]
        for j in range(n):
            if k>>j&1:
                for i in range(n-j): cols[i+j].append(x[i])
        out=[]
        for i,col in enumerate(cols):
            while len(col)>1:
                a,b=col.pop(),col.pop(); c=col.pop() if col else -1
                col.append(self.xor(a,b,c))
                if i+1<n: cols[i+1].append(self.majority(a,b,c))
            out.append(col[0] if col else -1)
        return out
    def add_stride(self,x):
        carry=-1; out=[]
        for j,z in enumerate(x):
            gb=1 if G>>j&1 else -1
            out.append(self.xor(z,gb,carry))
            if j+1<len(x): carry=self.majority(z,gb,carry)
        return out
    def stages(self,u):
        a,b=shifts(len(u))
        def shift(x,s):return [self.xor(v,x[i+s]) if i+s<len(x) else v for i,v in enumerate(x)]
        v=shift(u,a);y=self.multiply(v,K1);w=shift(y,b)
        return u,v,y,w,self.multiply(w,K2)

def columns(n):
    with open('matrix.txt') as f:
        for line in f:
            t=line.split()
            if int(t[0])==n:return list(map(lambda x:int(x,16),t[1:]))
    raise ValueError(n)
def observation(n):
    cols=columns(n); tables=[]
    for side in range(2):
        chunks=[]
        for k in range(0,n,8):
            table=[0]*256
            for x in range(1,256):
                bit=(x&-x).bit_length()-1
                table[x]=table[x&(x-1)]^(cols[side*n+k+bit] if k+bit<n else 0)
            chunks.append(table)
        tables.append(chunks)
    def project(u):
        z=0
        for side,v in enumerate((registers(u,n)[-1],registers((u+G)%(1<<n),n)[-1])):
            for t in tables[side]: z^=t[v&255];v>>=8
        return z
    return project
def fresh(n,t):
    c=Circuit();u=[c.var() for i in range(n)]
    regs=c.stages(u);r=c.stages(c.add_stride(u))[-1]; x=regs[-1]+r
    for i in range(n):
        value=c.xor(*(x[j] for j,k in enumerate(columns_cached(n)) if k>>i&1))
        c.s.add_clause([value if t>>i&1 else -value])
    return c,regs
columns_cached=lru_cache(None)(columns)
@lru_cache(None)
def dense_rows(n):
    return [sum(((c>>j)&1)<<i for i,c in enumerate(columns_cached(n))) for j in range(n)]
def case(n,d,basis,seed,negative,budget,project):
    N=1<<n; true=registers(seed,n);t=project(seed);c,regs=fresh(n,t)
    # A mixed guess uses four high bits of x_L in place of four high raw bits.
    extra=min(4,n-d) if basis==5 else 0
    primary=0 if basis==5 else basis
    free=d+extra
    prefix=true[primary]>>free
    if negative and n>free: prefix^=1
    x_high=true[4]>>(n-extra)
    if negative and n==free and extra:x_high^=1
    guesses=[(primary,j,prefix>>(j-free)&1) for j in range(free,n)]
    guesses.extend((4,n-extra+j,x_high>>j&1) for j in range(extra))
    assumps=[regs[b][j] if val else -regs[b][j] for b,j,val in guesses]
    oracle=[]
    for tail in range(1<<free):
        u=invert(prefix<<free|tail,primary,n)
        if extra and registers(u,n)[4]>>(n-extra)!=x_high:continue
        if project(u)==t: oracle.append(u)
    oracle.sort(); begin=monotonic(); found=[]; calls=0
    while True:
        sat,sol=c.s.solve(assumptions=assumps,confl_limit=budget);calls+=1
        if not sat: break
        u=sum(int(sol[z])<<i for i,z in enumerate(regs[0]))
        assert u in oracle and u not in found
        found.append(u)
        c.s.add_clause([-z if u>>i&1 else z for i,z in enumerate(regs[0])])
    elapsed=monotonic()-begin
    if sat is False: assert sorted(found)==oracle
    else:
        # Finish capped cases using Gray enumeration and a separate parity-row oracle.
        rows=dense_rows(n); fallback=[]
        a,b=shifts(n); mask=N-1
        def scalar(v):
            y=((v^(v>>a))*K1)&mask
            return ((y^(y>>b))*K2)&mask
        for leaf in range(1<<free):
            code=(prefix<<free)|(leaf^(leaf>>1))
            u=invert(code,primary,n)
            assert registers(u,n)[primary]==code
            pair=scalar(u)|(scalar((u+G)&mask)<<n)
            if extra and (pair&mask)>>(n-extra)!=x_high:continue
            if all(((r&pair).bit_count()^(t>>j))&1==0 for j,r in enumerate(rows)):fallback.append(u)
        assert sorted(fallback)==oracle
    return ('exact' if sat is False else 'limit'),len(oracle),len(found),calls,round(elapsed,6)
def main():
    parser=argparse.ArgumentParser();parser.add_argument('width',type=int,nargs='+')
    parser.add_argument('--free',nargs='+',type=int,default=[4,8,12]);parser.add_argument('--budget',type=int,default=2048)
    parser.add_argument('--repeat',type=int,default=1)
    a=parser.parse_args()
    print('n,d,basis,trial,sibling,status,expected,found,calls,seconds',flush=True)
    for n in a.width:
        project=observation(n)
        r=Random(n+0x3948d2)
        for k in range(a.repeat):
            seed=r.getrandbits(n)
            for d in a.free:
                if d>n:continue
                for b in ((0,) if d==n else range(6)):
                    for neg in (0,1) if d<n else (0,):
                        row=(n,d,b,k,neg)+case(n,d,b,seed,neg,a.budget,project)
                        print(*row,sep=',',flush=True)
if __name__=='__main__':main()
