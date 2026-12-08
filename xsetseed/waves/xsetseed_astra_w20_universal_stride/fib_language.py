"""Recognize exactly the stride strings containing a translated Fibonacci Cayley subgraph."""
from collections import Counter,deque
from functools import cache
from itertools import product
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'xsetseed_astra_w19_rectjoin'))
from markers import transitions,raw_rows

START=(((15,),()),)

@cache
def antichain(xs):
    return tuple(x for x in xs if not any(y!=x and y&x==y for y in xs))

@cache
def advance(state,g,r):
    out=[set(),set()];tr=transitions(g&1,g>>1)
    for last,group in enumerate(state):
        for st in group:
            for e in range(2-last):
                for x in (0,1):
                    z=tr[st][2*x+(x^r^e)]
                    if not z:return None
                    out[e].add(z)
    return tuple(antichain(tuple(sorted(x))) for x in out)

@cache
def step(states,g):
    return tuple(sorted({z for state in states for r in (0,1) if (z:=advance(state,g,r)) is not None}))

def graph():
    active=[START];ids={START:0};edges=[]
    for cur in active:
        row=[]
        for g in range(4):
            nxt=step(cur,g)
            if nxt not in ids:ids[nxt]=len(active);active.append(nxt)
            row.append(ids[nxt])
        edges.append(row)
    return active,edges

def periodic(g,trans):
    q=0;seen=set()
    while q not in seen:
        seen.add(q)
        for col in g:q=trans[q][col]
    return q

def audit():
    for L in range(1,5):
        N=1<<L;E=[x for x in range(N) if not (x&(x>>1))]
        for s,t in product(range(N),repeat=2):
            R=raw_rows(L,s,t);q=START
            for i in range(L):q=step(q,(s>>i&1)|((t>>i&1)<<1))
            truth=any(all(row>>(x^e^r)&1 for x,row in enumerate(R) for e in E) for r in range(N))
            assert bool(q)==truth

def prove_classification(nodes,edges):
    # The latest observed transition is unconstrained until another column arrives.
    init=(None,None,None);queue=deque([(0,init)]);seen={(0,init)}
    while queue:
        q,form=queue.popleft();assert bool(nodes[q])==(form is not False)
        for g,z in enumerate(edges[q]):
            f=False
            if form is not False:
                last,fixed,pending=form
                if pending is None or (pending in (1,2) and fixed in (None,pending)):
                    f=(g,pending if pending is not None else fixed,None if last is None else last^g)
            pair=(z,f)
            if pair not in seen:seen.add(pair);queue.append(pair)
    return len(seen)

def main():
    audit();nodes,edges=graph();dead=nodes.index(());freq={0:1}
    print('reachable product states in all-length classification',prove_classification(nodes,edges));print('states',len(nodes),'dead',dead);print('length,admit_translated_Fibonacci')
    for L in range(1,33):
        new=Counter()
        for q,count in freq.items():
            for v in edges[q]:new[v]+=count
        freq=new
        if L<=16 or L%8==0:print(L,sum(freq.values())-freq[dead],sep=',')
    print('state,00,10,01,11')
    for i,row in enumerate(edges):print(i,*row,sep=',')
    for P in range(1,11):
        found=[]
        for s,t in product(range(1<<P),repeat=2):
            g=[(s>>i&1)|((t>>i&1)<<1) for i in range(P)]
            if periodic(g,edges)!=dead:found.append((s,t))
        print('period',P,len(found),found[:16],flush=True)
if __name__=='__main__':main()
