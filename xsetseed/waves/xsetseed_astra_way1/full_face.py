import json
import numpy as np
from flint import nmod_mat
from structure import Model,U,interval_xor,linear,flatten
m=Model(64);s=m.s;delta=m.d
r=s if delta%(1<<s)==0 else s-1
base=m.seed&~((1<<s)-1)
if r<s and delta%(1<<s)>1<<r:base|=1<<r
degree_witness=interval_xor(base,1<<r,64,s)^linear(m.rows,interval_xor((base+delta)&m.mask,1<<r,64,s))
result={'degree_witness':hex(degree_witness),'free':r,'base':hex(base),
        'eight_fifty_six':flatten(m,0,64,8,None,560),
        'eight_face':flatten(m,base,r,8,None,561)}
print(json.dumps(result),flush=True)
cut=r//2;size=1<<cut
# Store one scalar bit only. Generate 64 columns at once for bounded workspace.
truth=np.empty((size,1<<(r-cut)),dtype=np.uint8)
rows=np.arange(size,dtype=U)[:,None]+U(base)
for j in range(0,truth.shape[1],64):
    ys=rows+(np.arange(j,j+64,dtype=U)[None,:]<<cut)
    truth[:,j:j+64]=m.syndrome(ys)&1
sing=np.linalg.svd(truth.astype(float),compute_uv=False)
threshold=max(truth.shape)*np.finfo(float).eps*sing[0]
print(json.dumps(dict(shape=list(truth.shape),svd_rank=int((sing>threshold).sum()),svd_threshold=threshold,
                least_singular=float(sing[-1]),largest_singular=float(sing[0]))),flush=True)
mod_rank=int(nmod_mat(truth.tolist(),65521).rank())
print(json.dumps(dict(shape=list(truth.shape),rank_mod_65521=mod_rank)),flush=True)

