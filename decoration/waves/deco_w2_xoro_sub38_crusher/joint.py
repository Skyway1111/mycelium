"""Universally determine new linear coordinates from small joint AND truth tables."""
import argparse
from collections import defaultdict
from functools import lru_cache
from itertools import combinations
import random
from circuit import Basis, HERE, bitids, setup

@lru_cache(None)
def inference(n,kernel):
    # The column-space kernel contains every locally known parity.
    points=[0]
    for i in range(n):
        points=[x|(p<<(i*3)) for x in points for p in (0,1,2,7)]
    fibres={}
    diff=Basis()
    for x in points:
        key=tuple((x&v).bit_count()%2 for v in kernel)
        if key in fibres:diff.add(x^fibres[key],0)
        else:fibres[key]=x
    known=Basis()
    for v in kernel:known.add(v,0)
    result=[]
    for v in range(1,1<<(3*n)):
        if all((r&v).bit_count()%2==0 for r,_ in diff.piv.values()) and known.add(v,0)[0]:
            result.append(v)
    return tuple(result)

def closure(packed,guesses,limit):
    dim,eq,forms,ids,groups=setup(packed)
    basis=Basis()
    for row,_ in eq:basis.add(row,0)
    for k in guesses:basis.add(forms[k],0)
    done=set()
    cert=[]
    while True:
        changed=False
        for k,g in enumerate(groups):
            if k in done:continue
            if any(basis.reduce(forms[g[i]])[0] for i in (0,1)):continue
            if basis.add(forms[g[3]],0)[0]: changed=True
            done.add(k)
        if changed:continue
        if len(basis.piv)==dim:return True,cert
        @lru_cache(None)
        def reduce(row):
            if not row:return 0
            n=row.bit_length()
            if n in basis.piv:return reduce(row^basis.piv[n][0])
            b=1<<(n-1)
            return b^reduce(row^b)
        live=[k for k in range(len(groups)) if k not in done]
        byrow=defaultdict(set)
        for k in live:
            for j in groups[k]:
                if x:=reduce(forms[j]):byrow[x].add(k)
        pairs={p for s in byrow.values() for p in combinations(sorted(s),2)}
        def test(t):
            bx=Basis()
            kern=[]
            rows=[forms[groups[k][i]] for k in t for i in (0,1,3)]
            for j,x in enumerate(rows):
                residual,mask=bx.add(reduce(x),1<<j)
                if not residual:kern.append(mask)
            if len(kern)<len(t):return False
            for v in inference(len(t),tuple(kern)):
                row=0
                for i in bitids(v):row^=rows[i]
                if basis.add(row,0)[0]:
                    cert.append((t,v))
                    return True
            return False
        if any(test(p) for p in sorted(pairs)):continue
        if limit>=3:
            nbr=defaultdict(set)
            for a,b in pairs:nbr[a].add(b);nbr[b].add(a)
            triples={tuple(sorted((a,b,c))) for b,ns in nbr.items() for a,c in combinations(ns,2)}
            if any(test(t) for t in sorted(triples)):continue
        return False,cert

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('case');ap.add_argument('file');ap.add_argument('--group',type=int,default=3);ap.add_argument('--seed',type=int,default=1337);ns=ap.parse_args()
    current=list(map(int,open(ns.file).read().split()))
    rng=random.Random(ns.seed)
    while True:
        options=current.copy();rng.shuffle(options)
        for v in options:
            rest=[k for k in current if k!=v]
            good,cert=closure(ns.case=='packed',rest,ns.group)
            if good:
                print('width',len(rest),'joint deductions',len(cert),flush=True)
                current=rest
                (HERE/(ns.file+'.joint')).write_text(' '.join(map(str,rest))+'\n')
                break
        else:break
    print('complete search width',len(current))
