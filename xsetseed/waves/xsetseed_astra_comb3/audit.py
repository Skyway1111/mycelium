"""Independent direct full-seed counts and consistency checks of the delivered tables."""
from pathlib import Path
import json
import re
import numpy as np
from language import *

def truth(n):
    doc=json.loads(Path(f'contraction{n}.json').read_text())
    B=inputs(n)[0]
    A=independent(random.Random(21491+n),n,n)
    anchors=doc['seeds']
    free=anchors[0]['free']
    base=int(anchors[0]['base'],16)
    mask=np.uint64((1<<n)-1)
    a,b=(30*n+32)//64,(27*n+32)//64
    def mix(u):
        u &= mask
        y=((u^(u>>a))*np.uint64(K1))&mask
        return ((y^(y>>b))*np.uint64(K2))&mask
    nums={d['r']:0 for d in anchors}
    for lo in range(0,1<<free,1<<16):
        ids=np.arange(lo,min(lo+(1<<16),1<<free),dtype=np.uint64)+np.uint64(base)
        h=mix(ids+np.uint64(G));l=mix(ids)
        yes=np.ones(len(ids),dtype=bool)
        for i in range(max(nums)):
            v=(np.bitwise_count(l&np.uint64(A[i]))^np.bitwise_count(h&np.uint64(B[i])))&1
            yes &= v==0
            if i+1 in nums:nums[i+1]+=int(yes.sum())
    for c in anchors:assert c['hits']==nums[c['r']]
    return nums

if __name__=='__main__':
    for n in (12,16,20,24,64):print(n,truth(n),flush=True)
    for uri in re.findall(r'\]\(([^)]*)\)',Path('REPORT.md').read_text()):
        assert Path(uri).exists(),uri
