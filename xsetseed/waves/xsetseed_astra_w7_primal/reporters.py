"""Reference reporters and small exact rectangle certificates on abstract labels."""
from itertools import product
from fractions import Fraction as F
from random import Random
import json

def value(t,z,mask):
    a,b,g=t
    return (b+(((z+a)&mask)^g))&mask

def trie_join(left,right,r):
    # Every node holds exactly the graphs containing its lower-bit point.
    stack=[(0,0,0,list(range(len(left))),list(range(len(right))))]
    hits=set(); node_count=0; occurrences=0; loads=[0]*(r+1)
    while stack:
        level,z,w,ls,rs=stack.pop()
        node_count+=1; loads[level]+=len(ls)+len(rs)
        if level==r:
            occurrences+=len(ls)*len(rs)
            hits.update(product(ls,rs))
            continue
        bit=1<<level; mask=2*bit-1
        for x in (z,z+bit):
            leftbins=[[],[]]; rightbins=[[],[]]
            for side,items,bins in ((left,ls,leftbins),(right,rs,rightbins)):
                for i in items: bins[value(side[i],x,mask)>>level].append(i)
            for j in (0,1):
                if leftbins[j] and rightbins[j]:
                    stack.append((level+1,x,w+j*bit,leftbins[j],rightbins[j]))
    return hits,node_count,occurrences,loads

def mitm(left,right,r):
    # Deterministic carry into both high additions once the low input is fixed.
    t=r//2; lo=(1<<t)-1; upper=(1<<(r-t))-1
    hits=set(); expansions=0
    for z in range(lo+1):
        bins={}
        for side,items in enumerate((left,right)):
            for i,(a,b,g) in enumerate(items):
                p=(a&lo)+z; q=(b&lo)+((p&lo)^(g&lo))
                key=q&lo
                lists=bins.setdefault(key,([],[]))
                induced=((a>>t)+(p>>t),(b>>t)+(q>>t),g>>t)
                lists[side].append((i,induced))
        for ls,rs in bins.values():
            if not ls or not rs: continue
            for u in range(upper+1):
                ws={}
                for i,fn in ls: ws.setdefault(value(fn,u,upper),[]).append(i)
                for j,fn in rs:
                    match=ws.get(value(fn,u,upper),[])
                    hits.update((i,j) for i in match)
                    expansions+=len(match)
    return hits,expansions

def r2_cover():
    # Within one parity component the quotient by equal functions gives K4 minus a matching.
    vertices=range(4); peak=F(0)
    for x,y in product(range(1,16),repeat=2):
        edges=sum(((x>>i)&(y>>j)&1) for i in vertices for j in vertices if i!=j)
        lhs=F(edges,12)**8; rhs=F(x.bit_count()*y.bit_count(),16)**5
        assert lhs<=rhs
        peak=max(peak,lhs/rhs)
    return str(peak)

def disjoint_table(xlist,ylist,d):
    leaves={}
    for j,y in enumerate(ylist): leaves.setdefault(y,[]).append(j)
    # At each prefix, compute all suffix subset-existence queries with a zeta transform.
    tables={}
    for depth in range(d+1):
        m=1<<(d-depth)
        for y in leaves:
            prefix,tail=divmod(y,m)
            if (depth,prefix) not in tables: tables[depth,prefix]=bytearray(m)
            tables[depth,prefix][tail]=1
        for (level,prefix),table in tables.items():
            if level!=depth: continue
            for j in range(d-depth):
                b=1<<j
                for s in range(m):
                    if s&b: table[s]|=table[s^b]
    pairs=set()
    for i,x in enumerate(xlist):
        frontier=[(0,0)]
        while frontier:
            depth,prefix=frontier.pop()
            if not tables.get((depth,prefix),b''): continue
            if not tables[depth,prefix][(~x)&((1<<(d-depth))-1)]: continue
            if depth==d:
                pairs.update((i,j) for j in leaves[prefix]); continue
            frontier.append((depth+1,2*prefix))
            if not (x>>(d-depth-1))&1: frontier.append((depth+1,2*prefix+1))
    return pairs

def main():
    rng=Random(782)
    print(json.dumps(dict(r2_rectangle_ratio=r2_cover())))
    for r in range(2,9):
        m=1<<r
        for name in ('random','late_conflict','disjoint'):
            n=min(64,m)
            if name=='random':
                left,right=[[[rng.randrange(m) for _ in range(3)] for _ in range(n)] for side in range(2)]
            else:
                if name=='late_conflict':
                    x=y=list(range(m//4,m//2))
                else:
                    x,y=[[rng.randrange(m//2) for _ in range(n)] for _ in range(2)]
                left=[(0,v,v) for v in x];right=[(0,-v,v) for v in y]
            got,nodes,occurrences,loads=trie_join(left,right,r)
            split,visits=mitm(left,right,r)
            oracle={(i,j) for i,l in enumerate(left) for j,h in enumerate(right)
                    if any(value(l,z,m-1)==value(h,z,m-1) for z in range(m))}
            assert oracle==got==split and occurrences==visits
            if name!='random': assert got==disjoint_table(x,y,r-1)
            if name=='late_conflict': assert loads[r-1]==4*3**(r-2)
            print(json.dumps(dict(r=r,n=len(left),case=name,pairs=len(got),trie_nodes=nodes,penultimate_load=loads[r-1],leaf_visits=visits)))
if __name__=='__main__': main()
