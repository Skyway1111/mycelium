"""Local alternating-stride arithmetic difference, with synchronizing-carry exclusions."""
from functools import cache
from itertools import product
from collections import Counter

@cache
def step_one(state,g,h,z):
    c,e,borrow,j,k=state
    result=[set(),set()]
    for x,y in product(range(2),repeat=2):
        jj=j+1 if x!=g else 0
        kk=k+1 if y!=h else 0
        if max(jj,kk)>=z: continue
        X=x+g+c;Y=y+h+e
        digit=((X^Y)&1)-(x^y)-borrow
        result[digit&1].add((X//2,Y//2,int(digit<0),jj,kk))
    return result


def graph(z,phase,fixed=None,limit=None):
    initials=product(range(2),range(2)) if fixed is None else [fixed]
    first=frozenset((c,e,0,0,0) for c,e in initials)
    states=[(first,0)]
    ids={states[0]:0}
    tables=[]
    for s,p in states:
        row=[]
        g=1-p;h=g^phase
        for digit in (0,1):
            nxt=frozenset().union(*(step_one(t,g,h,z)[digit] for t in s))
            key=(nxt,1-p)
            if key not in ids:
                ids[key]=len(states);states.append(key)
            row.append(ids[key])
        tables.append(row)
        if limit is not None and len(states)>limit: return None
    return states,tables


if __name__=='__main__':
    for z in (2,3,4):
        for phase in (0,1):
            states,tables=graph(z,phase)
            c=Counter({0:1})
            for _ in range(32):
                nxt=Counter()
                for i,n in c.items():
                    for j in tables[i]:nxt[j]+=n
                c=nxt
            print(z,phase,len(states),sum(not s for s,p in states),sum(n for i,n in c.items() if states[i][0]))

    for ph in (0,1):
        for c,e in product(range(2),repeat=2):
            states,rows=graph(3,ph,(c,e))
            bad={i for i,(state,_) in enumerate(states) if not state}
            while True:
                parents={i for i,row in enumerate(rows) if any(x in bad for x in row)}
                if parents<=bad:break
                bad|=parents
            flags=(1^c,(1^ph)^e)
            length=1 if any(flags) else 2
            bits={0:0}
            for k in range(length):
                bits={word|(b<<k):rows[i][b] for word,i in bits.items()
                      for b in (0,1) if states[rows[i][b]][0]}
            assert set(bits)=={flags[0]^flags[1]}
            assert set(bits.values()).isdisjoint(bad)
    print('all eight fixed-entry residue languages verified for every length')
