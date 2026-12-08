"""Find finite Wave-5-shaped lines and compare coset joins with the letter relation."""
from itertools import product
from math import gcd,isqrt
from fixed_leaf import cube
import json


def injective(p1,p2,q,k,h,d):
    a,b=(p1+p2)%q,(p1-p2)%q
    c=k-h
    if not a:
        return False
    inverse = pow(a*(1<<c),-1,q)
    for dv in range(1-(1<<d),1<<d):
        for du in range(1-(1<<c),1<<c):
            if not dv and not du:
                continue
            x=(-(b*(dv<<c)+p1*du)*inverse)%q
            if min(x,q-x)<(1<<h):
                return False
    return (1<<h)<=q


def constant_pair(p1,p2,q,L):
    a,b=(p1+p2)%q,(p1-p2)%q
    for v in range(1,q):
        x,y=(a*v%q<<L)//q,(b*v%q<<L)//q
        if x in (0,(1<<L)-1) and y in (0,(1<<L)-1):
            return True
    return False


def line(n,k,d,q):
    a,b=(30*n+32)//64,(27*n+32)//64
    L,B,h=a//4,1<<b,min(k,n-2*b)
    for r1 in range(1,isqrt(q)+1,2):
        for r2 in range(1,isqrt(q)+1):
            if gcd(r1,r2)>1:
                continue
            u=pow(q,-1,B)*r1%B
            p1=(q*u-r1)//B
            v=pow(q,-1,B)*(r2-p1)%B
            I=u+B*v
            p2=(q*I-B*r2-r1)//(B*B)
            if injective(p1,p2,q,k,h,d) and not constant_pair(p1,p2,q,L):
                return h,r1,r2,I,p1,p2
    raise ValueError('No suitable line')


def main():
    for n,k,d,q in [(48,6,2,509),(64,9,3,8191),(64,11,1,8191)]:
        h,r1,r2,I,p1,p2=line(n,k,d,q)
        c=k-h
        words=list(product(range(4),repeat=d))
        reduced,full=[],[]
        for word in words:
            g,u,v=cube(word)
            residues,precise=set(),set()
            for t in range(1<<k):
                x=t+((u+v)<<c)
                y=((t>>c)^g)+u-v-g
                chi=p1*x + (p2*y<<c)
                residues.add(chi%q)
                precise.add((chi+q*I*x)%(q<<k))
            assert len(residues)==1<<k
            reduced.append(residues)
            full.append(precise)
        pairs=0
        for i,x in enumerate(words):
            for j,y in enumerate(words):
                ok=all(l!=(r^1) for l,r in zip(x,y))
                assert bool(reduced[i]&reduced[j])==bool(full[i]&full[j])==ok
                pairs+=ok
        print(json.dumps(dict(n=n,k=k,h=h,d=d,Q=q,r1=r1,r2=r2,p1=p1,p2=p2,
                              tested=len(words)**2,edges=pairs)))
if __name__=='__main__':
    main()
