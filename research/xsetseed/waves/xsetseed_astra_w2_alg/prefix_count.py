from collections import defaultdict
import math
from common import *

def neutral(n,f):
    m,a,b=params(n)
    constraints={i:j for j in range(n-f,n) for i in range(j,-1,-a)}
    assert f<=a
    states={(0,(1<<f)-1):1}
    for i in range(n):
        step=defaultdict(int);g=G>>i&1
        for (carry,mask),c in states.items():
            elig=mask
            if i in constraints and i<n-1 and carry!=g:
                elig&=~(1<<(constraints[i]-(n-f)))
            for v in (0,1):
                if i>=n-f and v and (elig>>(i-(n-f))&1):continue
                step[((v+g+carry)>>1,elig)]+=c
        states=step
    return sum(states.values())
if __name__=='__main__':
    for f in range(1,10):
        count=neutral(64,f)
        print(f,count,math.log2(count),math.log2(count)+max(0,2*(27+f)-64))
