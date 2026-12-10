from common import *
from spectra import exact_rank,rmod
from decision import optimum
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from flint import nmod_mat
from functools import lru_cache
from itertools import combinations,product
import argparse

def nonsingular(a,p=17,want_rank=False):
    # Every float32 dot product is an exact integer for blocks of 64 and p<=257.
    a=np.array(a,dtype=np.float32,order='C')
    size=len(a)
    for j in range(0,size,64):
        b=min(64,size-j)
        panel=a[j:,j:j+b].astype(np.int32)
        swaps=[]
        for i in range(b):
            cand=np.flatnonzero(panel[i:,i])
            if not cand.size:
                return j+rmod(a[j:,j:].astype(np.int32),p) if want_rank else False
            k=i+int(cand[0])
            if k!=i:
                panel[[i,k]]=panel[[k,i]]; swaps.append((j+i,j+k))
            if i+1<b:
                v=(panel[i+1:,i]*pow(int(panel[i,i]),-1,p))%p
                panel[i+1:,i+1:]=(panel[i+1:,i+1:]-v[:,None]*panel[i,i+1:])%p
        for i,k in swaps: a[[i,k],j:]=a[[k,i],j:]
        e=j+b
        if e<size:
            D=nmod_mat(a[j:e,j:e].astype(int).tolist(),p).inv()
            inv=np.array([list(map(int,row)) for row in D.tolist()],np.float32)
            width=inv@a[j:e,e:]
            a[e:,e:]=(a[e:,e:] - a[e:,j:e]@(width%p))%p
    return size if want_rank else True

def rank_fast(a):
    if not a.any(): return 0
    if a.size<20000: return exact_rank(a.astype(np.int32))
    # Pivot on singleton rows and columns. Distinct neighbors give independent pivots.
    a=a.astype(np.uint8)
    a=a[np.any(a,axis=1)][:,np.any(a,axis=0)]
    base=0
    for _ in range(100):
        changed=False
        for turn in range(2):
            singleton=np.flatnonzero(a.sum(axis=1)==1)
            if len(singleton):
                pivots=np.unique(a[singleton].argmax(axis=1))
                base+=len(pivots)
                # All singleton rows on the same pivot disappear together.
                a=np.delete(np.delete(a,singleton,axis=0),pivots,axis=1)
                a=a[np.any(a,axis=1)][:,np.any(a,axis=0)]
                changed=True
            a=a.T
            if not a.size: return base
        if not changed: break
    if a.size<20000: return base+exact_rank(a.astype(np.int32))
    match=maximum_bipartite_matching(csr_matrix(a),perm_type='column')
    r=np.flatnonzero(match>=0); c=match[r]
    minor=a[np.ix_(r,c)]
    for p in [17,5,257]:
        if nonsingular(minor,p): return base+len(r)
    return base+exact_rank(a.astype(np.int32))

def cut(f,n,S):
    lo=[j for j in range(n) if S>>j&1]; hi=[j for j in range(n) if not S>>j&1]
    return rearrange(f,lo+hi).reshape(1<<len(hi),1<<len(lo))

def orderpeak(f,n,order):
    model=int(f.sum())
    bounds=[min(model,1<<min(i,n-i)) for i in range(1,n)]
    rs=[None]*(n-1)
    peak=0
    for j in sorted(range(n-1),key=lambda j:-bounds[j]):
        if bounds[j]<=peak: continue
        S=sum(1<<b for b in order[:j+1])
        rs[j]=rank_fast(cut(f,n,S))
        peak=max(peak,rs[j])
    return dict(peak=peak,cut_ranks=rs,cut_caps=bounds)

def optimal_mps(f,n,known,models):
    allbits=(1<<n)-1
    groups={}
    if len(models)<=6:
        for j in range(n):
            sig=tuple(int(x)>>j&1 for x in models)
            groups.setdefault(sig,[]).append(j)
    else: groups={j:[j] for j in range(n)}
    gs=list(groups.values())
    def enum_size(r):
        if len(gs)==n:
            for js in combinations(range(n),r): yield sum(1<<j for j in js)
        else:
            def recur(i,r,s):
                if r==0: yield s; return
                if i==len(gs): return
                for k in range(min(len(gs[i]),r)+1):
                    yield from recur(i+1,r-k,s)
                    if k<len(gs[i]): s|=1<<gs[i][k]
            yield from recur(0,r,0)
    cache={}
    def rank(s):
        sk=min(s,s^allbits)
        if sk not in cache:
            if len(models)<=6:
                rr,ri=np.unique(models&sk,return_inverse=True);cc,ci=np.unique(models&(allbits^sk),return_inverse=True)
                z=np.zeros((len(rr),len(cc)),dtype=np.uint8);z[ri,ci]=1
            else: z=cut(f,n,sk)
            cache[sk]=rank_fast(z)
        return cache[sk]
    if known<=1: return known
    mid=min(rank(s) for s in enum_size(n//2))
    if known==mid: return mid
    prev={}
    span=[r for r in range(1,n) if min(len(models),1<<min(n-r,r))>mid]
    for r in range(min(span),max(span)+1):
        curr={}
        for s in enum_size(r):
            children=[s^(1<<max(j for j in g if s>>j&1)) for g in gs if any(s>>j&1 for j in g)]
            curr[s]=max(rank(s),min(prev.get(t,mid) for t in children))
        prev=curr
    return min(prev.values())

def run(ns):
    for n in ns:
        u=np.arange(1<<n,dtype=U); m=Mixer(n); out=[]
        for paired,sparse in product((False,True),repeat=2):
            s=syndrome(m,u,rows(n,paired,sparse)); target=s[s.size//3]
            for c in sorted({1,4,8,min(16,n),n}):
                f=(((s^target)&((1<<c)-1))==0).astype(np.uint8)
                models=np.flatnonzero(f).astype(np.uint32)
                orders=[list(range(n)),list(range(n))[::2]+list(range(n))[1::2]]
                peak=[orderpeak(f,n,o) for o in orders]
                known=min(v['peak'] for v in peak)
                opt=optimal_mps(f,n,known,models) if n<=12 or len(models)<=5 else None
                multi=[]
                if n<=20:
                    for d in [3,4]:
                        groups=np.array_split(np.arange(n),d)
                        tr=[rank_fast(cut(f,n,sum(1<<int(j) for j in group))) for group in groups]
                        cap=min(len(models),int(np.prod(tr,dtype=object))//max(tr))
                        multi.append(dict(d=d,tucker=tr,CP_lower=max(tr),CP_upper=cap))
                out.append(dict(paired=paired,sparse=sparse,c=c,n=n,solutions=len(models),orders=orders,TT=peak,minimum_TT=opt,multi=multi))
                print(n,paired,sparse,c,[v['peak'] for v in peak],opt,flush=True)
                save('tensor_'+str(n),out)

if __name__=='__main__':
    import sys
    run(list(map(int,sys.argv[1:])))

