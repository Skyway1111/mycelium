from tensors import *
from domains import threshold
from itertools import combinations

def go(n):
    m=Mixer(n);sc=syndrome(m,np.arange(1<<n,dtype=U),rows(n))
    diff=sc^sc[sc.size//3];data=[]
    for c in sorted({1,4,8,min(n,16),n}):
        f=((diff&((1<<c)-1))==0).astype(np.uint8)
        for d in (3,4):
            groups=np.array_split(np.arange(n),d)
            ranks={}
            for size in range(1,d//2+1):
                for ids in combinations(range(d),size):
                    if 2*size==d and ids[0]!=0: continue
                    S=sum(1<<int(j) for g in ids for j in groups[g])
                    ranks[','.join(map(str,ids))]=rank_fast(cut(f,n,S))
            tr=[ranks[str(j)] for j in range(d)]
            low=max(ranks.values())
            if d==3:
                # 3-slice Koszul flattening. Each rank-one 3-tensor contributes rank <=2.
                dims=list(map(lambda t:1<<len(t),groups))
                A=f.reshape(tuple(reversed(dims))).transpose(2,1,0)[:3]
                o=np.zeros_like(A[0]);x,y,z=A.astype(np.int32)
                K=np.block([[o.astype(np.int32),z,-y],[-z,o,x],[y,-x,o]]).astype(np.int32)
                k=exact_rank(K);low=max(low,(k+1)//2)
            else:k=None
            data.append(dict(n=n,c=c,d=d,unfoldings=ranks,koszul_rank=k,CP_lower=low,
                             CP_upper=min(int(f.sum()),int(np.prod(tr,dtype=object))//max(tr))))
    return data
if __name__=='__main__':
    save('cp',[go(n) for n in [12,16,20]])
    base=0x3ca692d380000000
    sc=syndrome(Mixer(64),np.arange(256,dtype=U)|U(base),rows(64))
    save('threshold64',dict(base=base,lower_via_eight_variable_restriction=threshold((sc&1).astype(np.uint8))))

