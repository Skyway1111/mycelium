from common import *
from functools import lru_cache
from itertools import product,combinations
from ctypes import CDLL,c_int,c_void_p
from pathlib import Path
import argparse,time

native=CDLL(str(Path(__file__).resolve().with_name('widths.so')))
native.edge.argtypes=[c_void_p,c_int,c_int,c_void_p,c_int,c_void_p,c_void_p]

def edgevals(f,models,n,S):
    if len(models)<=32:
        groups={}
        for x in models:
            v=int(x)
            groups.setdefault(v&~S,[]).append(v&S)
        uniq={frozenset(xs) for xs in groups.values()}
        B={}; Z={}
        for i in range(n):
            if S>>i&1:
                b=1<<i
                B[i]=sum(any((v^b) not in q for v in q) for q in uniq)
                Z[i]=sum(any(v&b for v in q) for q in uniq)
        return B,Z
    r=S.bit_count()
    b=np.zeros(r,np.int32); z=b.copy()
    native.edge(f.ctypes.data,n,S,models.ctypes.data,len(models),b.ctypes.data,z.ctypes.data)
    ids=[i for i in range(n) if S>>i&1]
    return dict(zip(ids,map(int,b))),dict(zip(ids,map(int,z)))

def fixed(f,models,n,order):
    S=(1<<n)-1
    b=[]; z=[]
    for i in order:
        B,Z=edgevals(f,models,n,S)
        b.append(B[i]); z.append(Z[i]); S^=1<<i
    return [b,z]

def cap(n,r,k):
    # At most 2^(2^r)-2^(2^(r-1)) non-skipped truth functions for either reduction.
    abstract=(1<<(1<<r))-(1<<(1<<(r-1))) if r<=4 else 1<<n
    return min(abstract,k,1<<(n-r))

def optimum(f,models,n,hint,do_tt=False):
    # Equivalent columns of the complete model list give exact variable permutation symmetries.
    groups={}
    if len(models)<1000:
        for j in range(n):
            sig=np.packbits((models>>j)&1).tobytes()
            groups.setdefault(sig,[]).append(j)
    else: groups={j:[j] for j in range(n)}
    gs=list(groups.values())
    def enum(r):
        if len(gs)==n:
            for tup in combinations(range(n),r): yield sum(1<<j for j in tup)
        else:
            def subsets(i,left,s):
                if not left: yield s; return
                if i==len(gs): return
                for t in range(min(len(gs[i]),left)+1):
                    yield from subsets(i+1,left-t,s)
                    if t<len(gs[i]): s|=1<<gs[i][t]
            yield from subsets(0,r,0)
    def allowed(s):
        for g in gs:
            for j in reversed(g):
                if s>>j&1:
                    yield j; break
    cache={}
    def get(s):
        if s not in cache: cache[s]=edgevals(f,models,n,s)
        return cache[s]
    opt=[]
    for kind in range(2):
        hs=hint[kind]; upper=max(hs)
        if upper<=1:
            opt.append(upper); continue
        # First find an order-independent lower bound at the peak of the given order.
        r0=n-hs.index(upper)
        lower=upper
        for s in enum(r0):
            v=get(s)[kind]
            lower=min(lower,min(v[j] for j in allowed(s)))
        active=[r for r in range(1,n+1) if cap(n,r,len(models))>lower]
        if not active or upper==lower: opt.append(lower); continue
        prev={}
        for r in range(min(active),max(active)+1):
            curr={}
            for s in enum(r):
                v=get(s)[kind] if r in active else {}
                curr[s]=min(max(prev.get(s^(1<<j),lower),v.get(j,0)) for j in allowed(s))
            prev=curr
        opt.append(min(prev.values()))
    return opt

def graph_width(f):
    n=f.size.bit_length()-1
    return sum(bool(np.any((z:=f.reshape(-1,2,1<<i))[:,0]!=z[:,1])) for i in range(n))-1

def run(args):
    for n in args.width:
        m=Mixer(n); u=np.arange(1<<n,dtype=U); out=[]
        for paired,sparse in product((False,True),repeat=2):
            s=syndrome(m,u,rows(n,paired,sparse)); target=s[s.size//3]
            for c in sorted({1,4,8,min(16,n),n}):
                f=(((s^target)&((1<<c)-1))==0).astype(np.uint8)
                models=np.flatnonzero(f).astype(np.uint32)
                orders=[list(range(n)),list(reversed(range(n))),list(range(n))[::2]+list(range(n))[1::2]]
                ff=[fixed(f,models,n,o) for o in orders]
                o=None
                if n<=16 or len(models)<=5 or (n==20 and c==1 and paired and not sparse):
                    o=optimum(f,models,n,ff[0])
                out.append(dict(n=n,paired=paired,sparse=sparse,c=c,solutions=len(models),
                                final_factor_primal_treewidth=graph_width(f),orders=orders,fixed=ff,optimum=o))
                print(n,paired,sparse,c,len(models),o,flush=True)
                save('decision_'+str(n),out)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('width',nargs='+',type=int)
    run(ap.parse_args())

