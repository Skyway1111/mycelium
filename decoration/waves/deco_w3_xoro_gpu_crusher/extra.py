"""Express unresolved gate parities as residual rows and known phases."""
from native_circuit import W2
from circuit import Basis,setup,bitids
from functools import lru_cache


def prepare(d, raw=False):
    _,eq,forms,_,gates=setup(False)
    order=list(map(int,(W2/'full.order').read_text().split()))
    basis=Basis()
    nodes=[None,('zero',)]
    intern={nodes[1]:1}
    atm=[]
    def op(code,*xs):
        if code in ('^','&','|'):
            a,b=xs
            if code=='^':
                if a==b:return 1
                if a==-b:return -1
                if abs(a)==1:return b if a==1 else -b
                if abs(b)==1:return a if b==1 else -a
            if code=='&':
                if a==1 or b==1 or a==-b:return 1
                if a==-1 or a==b:return b
                if b==-1:return a
            if code=='|':return -op('&',-a,-b)
            xs=tuple(sorted(xs))
        k=(code,*xs)
        if k not in intern:intern[k]=len(nodes);nodes.append(k)
        return intern[k]
    def add(row,n):
        basis.add(row,1<<len(atm))
        atm.append(n)
    for r,m in eq:add(r,op('constant',m))
    @lru_cache(None)
    def value(expr):
        obs=0
        groups=[]
        for i in bitids(expr):
            n=atm[i]
            if nodes[abs(n)][0]=='constant':
                obs^=nodes[n][1]
            else:groups.append(n)
        n=op('constant',obs) if obs else 1
        for x in groups:n=op('^',n,x)
        return n
    done=set()
    for k in range(d+1):
        if k:
            r=forms[order[k-1]]
            if basis.reduce(r)[0]:add(r,op('bit',k-1))
        while True:
            did=False
            for j,g in enumerate(gates):
                if j in done:continue
                u,v,w=(basis.reduce(forms[i]) for i in [g[0],g[1],g[3]])
                if u[0] or v[0]:continue
                if w[0]:add(forms[g[3]],op('&',value(u[1]),value(v[1])))
                done.add(j);did=True
            if not did:break
    @lru_cache(None)
    def canonical(x):
        if not x:return 0,0
        p=basis.piv.get(x.bit_length())
        if p:
            r,v=canonical(x^p[0]);return r,v^p[1]
        h=1<<(x.bit_length()-1);r,v=canonical(x^h);return h^r,v
    if raw:
        return nodes,op,atm,[[canonical(forms[f]) for f in g] for i,g in enumerate(gates) if i not in done]
    views=[[ (r,value(p)) for r,p in (canonical(forms[f]) for f in g)] for i,g in enumerate(gates) if i not in done]
    return nodes,op,views
