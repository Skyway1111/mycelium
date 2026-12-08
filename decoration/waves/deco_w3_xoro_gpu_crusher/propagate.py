"""Compile bounded conditional Gaussian deductions into bitwise predicates."""
from collections import defaultdict
from functools import cache
from itertools import combinations
import random
from extra import prepare

def extend(d,turns,initial,observations,guesses,full,gaussian=True):
    nodes, op, views=prepare(d)
    @cache
    def val(k):
        if k<0:return full^val(-k)
        code,*xs=nodes[k]
        if code=='zero':return 0
        if code=='bit':return guesses[xs[0]]
        if code=='constant':
            ans=0;m=xs[0]
            while m:
                bit=m&-m
                ans^=observations[bit.bit_length()-1];m^=bit
            return ans
        a,b=map(val,xs)
        return a&b if code=='&' else a^b
    implication={}
    for j in range(1,8):
        for b in (0,1):
            pts=[z for z in (0,1,2,7) if (z&j).bit_count()%2==b]
            forced=[]
            for k in range(1,8):
                vs={(k&z).bit_count()%2 for z in pts}
                if len(vs)==1 and k!=j:forced.append((k-1,vs.pop()))
            implication[j-1,b]=forced
    rows={r for view in views for r,_ in view if r}
    tri=[]
    for a,b in combinations(sorted(rows),2):
        c=a^b
        if c>b and c in rows:tri.append((a,b,c))
    forced={(0,0):-1}
    active=initial
    results=[]
    @cache
    def weight(i):
        code,*xs=nodes[abs(i)]
        return 1+sum(min(weight(x),10**6) for x in xs) if code in ('^','&') else 1
    for turn in range(turns):
        fresh=defaultdict(set)
        def add(r,b,k):
            if val(k)&active:fresh[r,b].add(k)
        for view in views:
            for j,(r,phase) in enumerate(view):
                for rb in (0,1):
                    f=forced.get((r,rb))
                    if f is None:continue
                    for b in (0,1):
                        mask=op('&',f,phase if b^rb else -phase)
                        if not val(mask)&active:continue
                        for k,new in implication[j,b]:
                            rr,p=view[k]
                            if rr==r:continue
                            for nv in (0,1):
                                m=op('&',mask,p if nv^new else -p)
                                add(rr,nv,m)
        for group in tri:
            for i,r in enumerate(group):
                s,t=group[(i+1)%3],group[(i+2)%3]
                for a in (0,1):
                    fs=forced.get((s,a))
                    if fs is None:continue
                    for b in (0,1):
                        ft=forced.get((t,b))
                        if ft is not None:add(r,a^b,op('&',fs,ft))
        if gaussian and turn>=1:
            # Learn exact linear identities on sampled active bases. Coefficients
            # are fixed circuit rows. Each emitted consequence still guards on
            # every premise, independent of the training data.
            keys=sorted(r for r in rows if (r,0) in forced or (r,1) in forced)
            present=[(val(forced.get((r,0),1))|val(forced.get((r,1),1))) & active for r in keys]
            proofs=set()
            lanes=active
            while lanes:
                lane=lanes&-lanes;lanes^=lane
                piv={}
                def reduce(r,w):
                    while r and (p:=piv.get(r.bit_length())) is not None:
                        r^=p[0];w^=p[1]
                    return r,w
                for i,r in enumerate(keys):
                    if not (present[i]&lane):continue
                    x,w=reduce(r,1<<i)
                    if x:piv[x.bit_length()]=x,w
                    elif w.bit_count()<=9:
                        # A redundant row provides a possibly conflicting second proof.
                        proofs.add((r,w^(1<<i)))
                for r in rows:
                    if (val(forced.get((r,0),1))|val(forced.get((r,1),1))) & lane:continue
                    x,w=reduce(r,0)
                    if not x and w.bit_count()<=8:proofs.add((r,w))
            def terms(w):
                while w:
                    b=w&-w;w^=b
                    yield keys[b.bit_length()-1]
            for r,w in sorted(proofs,key=lambda rw:(rw[1].bit_count(),rw)):
                known=-1;value=1
                for a in terms(w):
                    f=forced.get((a,1),1)
                    anyv=op('|',f,forced.get((a,0),1))
                    known=op('&',known,anyv)
                    value=op('^',value,f)
                add(r,0,op('&',known,-value))
                add(r,1,op('&',known,value))
        # Omitting redundant sampled deductions weakens the filter soundly.
        grew=False
        for key,choices in fresh.items():
            old=forced.get(key,1)
            for k in sorted(choices,key=lambda x:(weight(x),x)):
                if val(k)&active&~val(old):
                    old=op('|',old,k);grew=True
            if old!=1:forced[key]=old
        conflicts=[]
        for r in {r for r,b in forced}:
            fail=op('&',forced.get((r,0),1),forced.get((r,1),1))
            if val(fail)&active:conflicts.append(fail)
        while conflicts:
            k=max(conflicts,key=lambda x:(val(x)&active).bit_count()/(1+weight(x)**.5))
            conflicts.remove(k)
            if val(k)&active:
                results.append(k);active&=~val(k)
        print('affine pass',d,turn+1,'live',active.bit_count(),'constraints',len(results),'gates',len(nodes),flush=True)
        if not grew or not active:break
    return nodes,results,active
