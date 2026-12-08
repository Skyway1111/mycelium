"""Cyclic sum of two physical support diagrams in the interleaved digit order."""
from functools import cache
from language import START,FINAL,advance,columns,direct,full_trans,shifts,support,alternating
from random import Random


def counts(n,g):
    a,_=shifts(n)
    m=n-a
    seq=list(columns(n,g,0,m))
    rad=[4 if obs==3 else 2 for *_,obs in seq]
    nodes=[None,None]
    ids={}

    def node(i,children):
        if not any(children): return 0
        key=(i,tuple(children))
        if key not in ids:
            ids[key]=len(nodes)
            nodes.append(key[1])
        return ids[key]

    @cache
    def physical(i,state):
        if not state:return 0
        if i==a:return int(bool(state & FINAL))
        return node(i,[physical(i+1,advance(state,t)) for t in full_trans(*seq[i])])

    @cache
    def merge(i,x,y):
        if not y or x==y:return x
        if not x:return y
        return node(i,[merge(i+1,min(j,k),max(j,k)) for j,k in zip(nodes[x],nodes[y])])

    @cache
    def add(i,x,y,c0,c1,seam):
        if not x or not y:return 0
        if i==a:return int(c0==seam)
        out=[0]*rad[i]
        for t,u in enumerate(nodes[x]):
            if not u:continue
            for s,v in enumerate(nodes[y]):
                if not v:continue
                lo=(t&1)+(s&1)+c0
                hi=(t>>1)+(s>>1)+c1 if rad[i]==4 else 0
                label=(lo&1)|((hi&1)<<1)
                q=add(i+1,min(u,v),max(u,v),lo//2,hi//2,seam)
                out[label]=merge(i+1,min(out[label],q),max(out[label],q))
        return node(i,out)

    @cache
    def size(x):
        return x if x<2 else sum(size(y) for y in nodes[x])

    root=physical(0,START)
    u,v=[add(0,root,root,0,c,c) for c in (0,1)]
    return size(root),size(merge(0,min(u,v),max(u,v)))


if __name__=='__main__':
    rng=Random(18066)
    for n in range(8,18):
        a,_=shifts(n)
        for g in [0,1,alternating(n),rng.randrange(1<<n),((1<<a)-1)<<a]:
            S=direct(n,g)
            wanted=len({(u+v)% (1<<(n-a)) for u in S for v in S})
            assert counts(n,g)==(len(S),wanted)
    print('physical diagram and cyclic addition: 50 full brute-force comparisons')
    tests=0
    for n in (8,9,11,13):
        a,_=shifts(n);m=n-a;q=1<<m
        for g in (range(1<<n) if n<=9 else [rng.randrange(1<<n) for _ in range(100)]):
            S=direct(n,g);low=g% (1<<a);entry=1-((g>>a)&1)
            count=low if entry else (1<<a)-low
            assert 4*len(S)*(1<<a)>=count*q
            if ((g>>(a-1))^(g>>a))&1:
                assert all(x in S for x in range(1-(g&1),q,2))
            tests+=1
    print('physical entropy and parity-coset checks',tests)
    n=64
    for g in [0,1,(1<<29)-1,((1<<30)-1)<<30,alternating(n),Random(791).randrange(1<<n)]:
        v,d=counts(n,g)
        assert v==support(n,g)
        if v>1<<33:assert d==1<<34
        print('n=64',hex(g),v,d)
