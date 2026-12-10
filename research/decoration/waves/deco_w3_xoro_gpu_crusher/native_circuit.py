"""Synthesize short XOR paths between the original state, sum and carry wires."""
import itertools
import sys
from collections import deque
from pathlib import Path
sys.dont_write_bytecode=True
W2=Path(__file__).resolve().parent.parent/'deco_w2_xoro_sub38_crusher'
sys.path.insert(0,str(W2))
from circuit import setup,Basis,bitids


def synthesize(projections=False):
    dim,eq,forms,_,gs=setup(False)
    guess=[forms[int(i)] for i in (W2/'full.order').read_text().split()]
    wires=set(forms)|{r for r,_ in eq}|{0}
    # Pairwise native wire relations supply intermediate values independently
    # of the arbitrary pivot order used for rank and reachability.
    adjacent={r:[] for r in wires}
    for a,b in itertools.combinations(sorted(wires-{0}),2):
        c=a^b
        if c>b and c in wires:
            adjacent[a].append((b,c));adjacent[b].append((a,c));adjacent[c].append((a,b))

    nodes=[None,('zero',)]
    lookup={nodes[1]:1}
    def emit(op,*xs):
        if op in ('^','&'):
            a,b=xs
            if op=='^':
                if a==b:return 1
                if a==1:return b
                if b==1:return a
            if op=='&':
                if a==b:return a
                if 1 in xs:return 1
            xs=tuple(sorted(xs))
        key=op,*xs
        if key not in lookup:
            lookup[key]=len(nodes);nodes.append(key)
        return lookup[key]
    vals={0:1}
    basis=Basis()
    atoms=[]
    atom_forms={}
    def remember(row,node):
        if row in vals:return
        q=deque([(row,node)])
        while q:
            r,n=q.popleft()
            if r in vals:continue
            vals[r]=n
            for x,y in adjacent.get(r,()):
                if x in vals and y not in vals:q.append((y,emit('^',n,vals[x])))
                elif y in vals and x not in vals:q.append((x,emit('^',n,vals[y])))
    def independent(row,node):
        basis.add(row,1<<len(atoms))
        atom_forms[row]=1<<len(atoms)
        atoms.append(node)
        remember(row,node)
    for r,obs in eq:independent(r,emit('constant',obs))
    def realize(r):
        if r in vals:return vals[r]
        rr,v=basis.reduce(r);assert not rr
        # The original bit equations are low weight. Try a ternary XOR
        # before falling back to a longer combination of independent rows.
        known=list(vals)
        for a in known:
            if r^a in vals:
                n=emit('^',vals[a],vals[r^a]);remember(r,n);return n
        for ix,a in enumerate(known):
            need=r^a
            for b in known[ix+1:]:
                if need^b in vals:
                    n=emit('^',vals[a],emit('^',vals[b],vals[need^b]))
                    remember(r,n)
                    return n
        terms=[]
        for x in known:
            if x not in atom_forms:atom_forms[x]=basis.reduce(x)[1]
        while v.bit_count()>3:
            best=min(known,key=lambda x:(v^atom_forms[x]).bit_count())
            if (v^atom_forms[best]).bit_count()+1>=v.bit_count():break
            terms.append(vals[best]);v^=atom_forms[best]
        terms.extend(atoms[i] for i in bitids(v))
        n=1
        for x in terms:n=emit('^',n,x)
        remember(r,n)
        return n

    extra=[]
    remaining=set(range(len(gs)))
    checks=[[] for _ in range(42)]
    for d in range(42):
        def reject(mask):checks[d].append(mask)
        if d:
            r=guess[d-1];n=emit('bit',d-1)
            if not basis.reduce(r)[0]:reject(emit('^',n,realize(r)))
            else:independent(r,n)
        while True:
            options=[]
            for j in remaining:
                u,v,w=(forms[gs[j][k]] for k in (0,1,3))
                if not basis.reduce(u)[0] and not basis.reduce(v)[0]:
                    options.append(((u not in vals)+(v not in vals),j,u,v,w))
            if not options:break
            _,j,u,v,w=min(options)
            prod=emit('&',realize(u),realize(v))
            if not basis.reduce(w)[0]:reject(emit('^',realize(w),prod))
            else:independent(w,prod)
            remaining.remove(j)
        # Reject the missing point of any rank-two projected AND.
        for j in sorted(remaining):
            known=[(m,forms[gs[j][m-1]]) for m in range(1,8) if not basis.reduce(forms[gs[j][m-1]])[0]]
            if len(known)!=3:continue
            (m,a),(n,b)=known[:2]
            points={(((m&t).bit_count()&1),((n&t).bit_count()&1)) for t in (0,1,2,7)}
            for x,y in ({(0,0),(0,1),(1,0),(1,1)}-points):
                aa=realize(a);bb=realize(b)
                reject(emit('&',aa if x else -aa,bb if y else -bb))
        if projections and d==40:
            from functools import cache
            from collections import defaultdict
            @cache
            def canon(r):
                if not r:return 0
                p=basis.piv.get(r.bit_length())
                if p:return canon(r^p[0])
                h=1<<(r.bit_length()-1)
                return h^canon(r^h)
            @cache
            def phase(r):
                if r in vals:return vals[r]
                for a,n in vals.items():
                    if r^a in vals:return emit('^',n,vals[r^a])
                q,rep=basis.reduce(r);assert not q
                constant=0;parts=[]
                for i in bitids(rep):
                    n=atoms[i]
                    if nodes[n][0]=='constant':constant^=nodes[n][1]
                    else:parts.append(n)
                n=emit('constant',constant) if constant else 1
                for p in parts:n=emit('^',n,p)
                return n
            demands=defaultdict(set)
            for j in sorted(remaining):
                vv=[forms[z] for z in gs[j]]
                for i,f in enumerate(vv):
                    if canon(f):continue
                    for b in (0,1):
                        points=[z for z in (0,1,2,7) if (z&(i+1)).bit_count()%2==b]
                        trig=phase(f) if b else -phase(f)
                        for k,h in enumerate(vv):
                            residue=canon(h)
                            values={(z&(k+1)).bit_count()%2 for z in points}
                            if residue and len(values)==1:demands[residue].add((j,trig,h,values.pop()))
            for terms in demands.values():
                for (j,a,f,b),(k,c,h,e) in itertools.combinations(sorted(terms),2):
                    if j==k:continue
                    m=phase(f^h)
                    extra.append(emit('&',emit('&',a,c),-m if b^e else m))
            extra=list(dict.fromkeys(extra))
    seen=set()
    for d,row in enumerate(checks):
        checks[d]=[x for x in dict.fromkeys(row) if x not in seen and x!=1]
        seen.update(row)
    state=[realize(1<<i) for i in range(64)]
    print('native circuit',len(nodes),[(i,len(c)) for i,c in enumerate(checks) if c])
    return (nodes,checks,state,extra) if projections else (nodes,checks,state)

if __name__=='__main__':synthesize()
