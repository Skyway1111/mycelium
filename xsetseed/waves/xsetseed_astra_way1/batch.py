import json,math,sys,random
import numpy as np
from structure import Model,U
from common import K1,G,linear,invrows,basis
def run(n):
    m=Model(n)
    N=1<<n;a=(30*n+32)//64
    support=np.zeros(N,dtype=bool)
    hit=np.zeros(N,dtype=np.uint32)
    ik=U(pow(K1,-1,N));mask=U(N-1)
    for lo in range(0,N,1<<18):
        x=np.arange(lo,min(N,lo+(1<<18)),dtype=U)
        v=(x+U(G))&mask
        D=((v^(v>>a))-(x^(x>>a)))&mask
        support[D]=True
        D2=m.invdiff(x)*ik&mask
        np.add.at(hit,D2,1)
    assert hit.sum()==N
    blocks=support
    k=0
    while True:
        z=blocks[::2]&blocks[1::2]
        if not z.any():break
        blocks=z;k+=1
    start=int(np.flatnonzero(blocks)[0])<<k
    offslice=hit[start:start+(1<<k)]
    rng=random.Random(187+n);c=n//2;size=1<<c
    li=range(size) if size<=256 else [0]+rng.sample(range(1,size),255)
    hi=range(size) if size<=256 else [0]+rng.sample(range(1,size),255)
    x=np.array(li,dtype=U)[:,None]+(np.array(hi,dtype=U)[None,:]<<c)
    def anchored(arr):
        xd=arr^arr[:,:1]^arr[:1,:]^arr[0,0]
        md=(arr-arr[:,:1]-arr[:1,:]+arr[0,0])&mask
        return dict(shape=list(x.shape),xor_mixed_rank=len(basis(map(int,xd.flat))),
                    modular_mixed_zero_count=int((md[1:,1:]==0).sum()),interior=int(md[1:,1:].size))
    irows=invrows(m.rows)
    # y-parameter and x_H-parameter independently reproduce the same histogram.
    inverse_model=Model(n);from structure import look
    inverse_model.lut=look(irows)
    dd=(m.fi(inverse_model.mat(m.f(x)^U(m.t)))-x)&mask
    return dict(n=n,support_size=int(support.sum()),inverse_distinct_D=int((hit>0).sum()),largest_bin=int(hit.max()),
        solutions_over_support=int(hit[support].sum()),support_queried_fraction=int(hit[support].sum())/N,
        longest_aligned_block_start=start,block_log2=k,block_solutions=int(offslice.sum()),
        block_nonempty=int((offslice>0).sum()),block_max=int(offslice.max()),xH_derivatives=anchored(m.invdiff(x)),
        yL_derivatives=anchored(dd),dense_target_planted_at=m.seed)
if __name__=='__main__':
    for n in sys.argv[1:]:
        print(json.dumps(run(int(n))),flush=True)

