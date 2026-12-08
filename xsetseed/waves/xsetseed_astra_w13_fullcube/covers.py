"""Optimize all false-positive rectangle unions for r<=2 and enumerate physical target fibers."""
from pathlib import Path
import sys
import numpy as np

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'xsetseed_astra_w12_affinesplit'))
from checks import gadget


def optima(r):
    side=1<<r
    states=np.arange(1<<(side*side),dtype=np.int64)
    price=np.full(states.shape,10000,dtype=np.int32)
    price[0]=0
    for a in range(1,1<<side):
        for b in range(1,1<<side):
            mask=sum(b<<(x*side) for x in range(side) if a>>x&1)
            np.minimum.at(price,states|mask,price+a.bit_count()+b.bit_count())
    for flavor in ('product','parity'):
        for t in range(side if flavor=='product' else 2):
            rel=sum(1<<(x*side+y) for x in range(side) for y in range(side)
                    if (x&y if flavor=='product' else (x&y).bit_count()%2)==t)
            choose=(states&rel)==rel
            best=int((price[choose]+np.bitwise_count(states[choose]^rel)).min())
            print('exact','',r,flavor,t,rel.bit_count(),int(price[rel]),best,sep=',')


def emit(r,t,mode):
    full=(1<<r)-1
    if mode=='product':
        def visit(i,x,y):
            if i==r:
                yield x,y
            elif t>>i&1:
                yield from visit(i+1,x|(1<<i),y|(1<<i))
            else:
                for dx,dy in ((0,0),(1,0),(0,1)):
                    yield from visit(i+1,x|(dx<<i),y|(dy<<i))
        yield from visit(0,0,0)
    else:
        for x in range(full+1):
            if not x:
                if not t:
                    for y in range(full+1):yield x,y
                continue
            pivot=x&-x
            y=full^pivot
            while True:
                yield x,y|(((t^((x&y).bit_count()%2))!=0)*pivot)
                if not y:break
                y=(y-1)&(full^pivot)


if __name__=='__main__':
    print('kind,n,r,predicate,informative_target,truth_pairs,pure_records,optimal_load_plus_false')
    for r in (1,2):optima(r)
    for n,wide in [(32,False),(48,False),(64,False),(64,True)]:
        result=gadget(n,wide=wide)
        r=result[2];side=1<<r
        for mode in ('product','parity'):
            totals=0
            for t in range(side if mode=='product' else 2):
                got=sorted(emit(r,t,mode))
                ref=[(x,y) for x in range(side) for y in range(side) if
                     (x&y if mode=='product' else (x&y).bit_count()%2)==t]
                assert got==ref
                totals+=len(got)
            assert totals==result[4]
            print('physical',n,r,mode,'all',totals,'','',sep=',')
