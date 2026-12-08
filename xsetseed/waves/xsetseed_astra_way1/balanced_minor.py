import json,random
import numpy as np
from flint import nmod_mat
from structure import Model,U
m=Model(64);rng=random.Random(158485);k=4096
a=np.array(rng.sample(range(1<<32),k),dtype=U)[:,None]
b=np.array(rng.sample(range(1<<32),k),dtype=U)[None,:]<<32
bits=np.empty((k,k),dtype='uint8')
for i in range(0,k,32):bits[i:i+32]=m.syndrome(a[i:i+32]+b)&1
s=np.linalg.svd(bits.astype(float),compute_uv=False)
rank=int(nmod_mat(bits.tolist(),65521).rank())
print(json.dumps(dict(rows=k,cols=k,seed=158485,real_svd_rank=int((s>k*np.finfo(float).eps*s[0]).sum()),
                   modular_rank=rank,least_singular=float(s[-1]),largest_singular=float(s[0]))))

