"""All-memory periodic dual for independent per-site scores after triangular bijections."""
from argparse import ArgumentParser
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import lcm
import csv
import numpy as np
FAMILIES=(('001','010'),('0001','0010'),('01','001'))
from graph import digit

@cache
def signs(n):
    return (1-2*((np.arange(1<<(n-1),dtype='int32')[:,None]>>np.arange(n,dtype='int32'))&1))

def carry(word,probs,h):
    const,linear=Q(0),Q(1)
    for j in range(h,h+lcm(len(word),len(probs))):
        p=probs[j%len(probs)];s=int(word[j%len(word)])
        a,b=(p,1-p) if s else (0,p)
        const,linear=a+b*const,b*linear
    return const/(1-linear)

@cache
def table(a,b,m,h):
    n=1<<m;s,t=digit(a,m,h-m),digit(b,m,h-m);flag=int(a[h%len(a)])^int(b[h%len(b)])
    X=np.arange(n)[:,None];Y=X.T;v=X^Y;out=[]
    for i,j in product((0,1),repeat=2):
        u,w=X+s+i,Y+t+j;dst=(u^w)&(n-1);f=1-2*((u//n)^(w//n)^flag)
        out.append((v,dst,f))
    return out

def bound(a,b,m,h,probs):
    # The other raw lane is fair. Condition on both past raw histories at h-m.
    n=1<<m;period=len(probs);P=[probs[(h-m+j)%period] for j in range(m)]
    den=np.prod([p.denominator for p in P],dtype='int64');wt=np.ones(n,dtype='int64')
    for j,p in enumerate(P):wt*=np.where((np.arange(n)>>j)&1,p.numerator,p.denominator-p.numerator)
    u=carry(a,probs,h-m);v=carry(b,(Q(1,2),),h-m);answer=Q(0)
    for (i,j),(x,y,f) in zip(product((0,1),repeat=2),table(a,b,m,h)):
        M=np.zeros((n,n),dtype='int64');np.add.at(M,(x,y),f*wt[:,None])
        cap=int(np.abs(signs(n)@M).sum(1).max());answer+=(u if i else 1-u)*(v if j else 1-v)*Q(cap,int(n*den))
    return answer

def find(a,b,m):
    choices=tuple(map(Q,('1/3','1/2','2/3','1/4','3/4')));best=Q(2)
    for probs in product(choices,repeat=len(a)):
        values=[bound(a,b,m,h,probs) for h in range(lcm(len(a),len(b)))]
        if max(values)<best:
            best=max(values);print(a,b,m,tuple(map(str,probs)),list(map(str,values)),flush=True)
        if best<=Q(3,5):return

if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--search',action='store_true');p.add_argument('--memory',type=int,default=2);o=p.parse_args()
    if o.search:find('0001','0010',o.memory)
    else:
        import sys
        out=csv.writer(sys.stdout,lineterminator='\n')
        out.writerow(['lane1','lane2','phase','exact_abs_correlation_ceiling'])
        for a,b in FAMILIES:
            probs=tuple(map(Q,('1/2','1/2','1/3','2/3'))) if a=='0001' else (Q(1,2),)
            for h in range(lcm(len(a),len(b))):
                v=bound(a,b,o.memory,h,probs);assert v<=Q(3,5);out.writerow([a,b,h,v])
