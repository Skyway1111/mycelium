from common import *
from scipy.linalg import svd
from itertools import product
import sys

def exactwidth(scopes,n):
    edges=[sum(1<<v for v in S) for S in scopes]
    graph=[0]*n
    for S in edges:
        for j in range(n):
            if S>>j&1: graph[j]|=S^(1<<j)
    lower=max(w.bit_count()-1 for w in edges)
    def search(graph,remaining,k):
        if not remaining: return True
        for j in sorted(remaining,key=lambda j:graph[j].bit_count()):
            nb=graph[j]
            if nb.bit_count()>k: continue
            new=graph.copy(); rest=remaining-{j}
            for x in rest:
                if nb>>x&1: new[x]=(new[x]|nb)&~((1<<j)|(1<<x))
            if search(new,rest,k): return True
        return False
    return next(k for k in range(max(0,lower),n) if search(graph,set(range(n)),k))

def tied(sc,n):
    group={}
    for j in range(n):
        v=sc.reshape(-1,2,1<<j)
        x=int(np.bitwise_or.reduce((v[:,0]^v[:,1]).ravel()))
        for bit in range(n):
            if x>>bit&1: group.setdefault(bit,set()).add(j)
    return group

def run():
    allout=[]
    for n in (12,16,20,24):
        m=Mixer(n); u=np.arange(1<<n,dtype=U)
        for paired,sparse in product((False,True),repeat=2):
            sc=syndrome(m,u,rows(n,paired,sparse))
            target=sc[sc.size//3]
            diff=(sc^target).astype(np.uint32)
            scopes=tied(sc,n)
            for c in sorted({1,4,8,min(16,n),n}):
                mask=(1<<c)-1; x=diff&mask
                row=dict(n=n,c=c,paired=paired,sparse=sparse,treewidth=exactwidth([scopes[j] for j in range(c)],n),prefix=[])
                if paired and not sparse:
                    for k in range(n+1):
                        # Each slice varies the low k bits.
                        z=x.reshape(-1,1<<k)
                        independent=np.bitwise_and.reduce(z,axis=1)==0
                        exact=np.any(z==0,axis=1)
                        row['prefix'].append([k,int(exact.sum()),int(independent.sum()),len(z)])
                    if n in (12,16,20) and c in (1,4,8):
                        A=(x==0).astype(float).reshape(1<<(n//2),-1)
                        U1,s,V=svd(A,full_matrices=False,check_finite=False)
                        ranks=sorted({len(s)//16,len(s)//2,metrics(s)['r10']})
                        row['truncated']=[]
                        for r in ranks:
                            y=(U1[:,:r]*s[:r])@V[:r]
                            pred=y>=.5
                            row['truncated'].append(dict(rank=r,FN=int(np.sum((A==1)&~pred)),FP=int(np.sum((A==0)&pred)),ones=int(A.sum())))
                allout.append(row)
        print(n,flush=True)
    save('pruning',allout)

if __name__=='__main__': run()

