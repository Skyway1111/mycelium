import sys
from circuit import setup
name,order=sys.argv[1:]
_,_,forms,_,_=setup(name=='packed')
with open(order+'.coords','w') as f:
    for idx in open(order).read().split():
        print(*[(forms[int(idx)]>>(64*k))&((1<<64)-1) for k in range(10)],file=f)
