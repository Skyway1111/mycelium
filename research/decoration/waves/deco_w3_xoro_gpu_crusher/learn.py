"""Extract guarded affine contradictions from exact propagation on training prefixes."""
import random
from functools import cache
from extra import prepare


def train(d, sample, obs, guesses, full, count, limit=10):
    nodes,op,atoms,views=prepare(d,True)
    @cache
    def sim(k):
        if k<0:return full^sim(-k)
        code,*xs=nodes[k]
        if code=='zero':return 0
        if code=='bit':return guesses[xs[0]]
        if code=='constant':
            v=0;m=xs[0]
            while m:
                b=m&-m;m^=b;v^=obs[b.bit_length()-1]
            return v
        a,b=map(sim,xs)
        return a&b if code=='&' else a^b
    # A phase vector's low bit is its literal constant. Other bits name
    # observed values, decisions and already-closed nonlinear gates.
    views=[[(r,p<<1) for r,p in v] for v in views]
    rows=sorted({r for g in views for r,_ in g})
    row_index={r:i for i,r in enumerate(rows)}
    dense=[[(row_index[r],v) for r,v in g] for g in views]
    imp={}
    for j in range(1,8):
        for b in (0,1):
            pts=[z for z in (0,1,2,7) if (z&j).bit_count()%2==b]
            eq=[]
            for k in (1,2,4,3,5,6,7):
                bs={(z&k).bit_count()%2 for z in pts}
                if k!=j and len(bs)==1:eq.append((k-1,bs.pop()))
            imp[j-1,b]=eq
    def learn(assignment):
        pivot={}
        labels={}
        guards=[]
        def literal(phase):
            if phase<=1:return 0
            # Record the assignment as an affine expression equal to zero.
            z=phase^((assignment&phase).bit_count()&1)
            if z not in labels:
                labels[z]=1<<len(guards);guards.append(z)
            return labels[z]
        def reduce(r,e,premise):
            while r and (v:=pivot.get(r.bit_length())) is not None:
                r^=v[0];e^=v[1];premise|=v[2]
            return r,e,premise
        proofs=set()
        for turn in range(14):
            reduced=[reduce(r,0,0) for r in rows]
            candidates=[]
            for g in dense:
                for j,(ix,p) in enumerate(g):
                    rem,v,why=reduced[ix]
                    if rem:continue
                    phase=v^p
                    if why.bit_count()>=limit:continue
                    b=(assignment&phase).bit_count()&1
                    prem=why|literal(phase)
                    for k,bit in imp[j,b]:
                        dest,p2=g[k]
                        rem,e,why2=reduced[dest]
                        val=e^p2^bit
                        guard=prem|why2
                        if guard.bit_count()>limit:continue
                        if rem:
                            candidates.append((guard.bit_count(),rem,val,guard))
                        elif val and (val&assignment).bit_count()&1:
                            guard|=literal(val)
                            if guard.bit_count()<=limit:proofs.add(guard)
            if proofs:break
            advanced=False
            for _,r,v,why in sorted(candidates):
                r,v,why=reduce(r,v,why)
                if why.bit_count()>limit:continue
                if r:
                    pivot[r.bit_length()]=r,v,why
                    advanced=True
                elif (v&assignment).bit_count()&1:
                    why|=literal(v)
                    if why.bit_count()<=limit:proofs.add(why)
            if proofs or not advanced:break
        return {tuple(sorted(guards[i] for i in range(len(guards)) if (pr>>i)&1)) for pr in proofs}
    sampled=[]
    bits=sample
    while bits:
        b=bits&-bits;bits^=b;sampled.append(b.bit_length()-1)
    random.Random(20261208+d).shuffle(sampled)
    allproof=set()
    atom_values=[sim(n).to_bytes((full.bit_length()+7)//8,'little') for n in atoms]
    for lane in sampled[:count]:
        assign=1
        for i,a in enumerate(atom_values):assign|=((a[lane>>3]>>(lane%8))&1)<<(i+1)
        allproof.update(learn(assign))
    @cache
    def expression(f):
        phase=-1 if f&1 else 1
        f>>=1;target=0
        while f:
            b=f&-f;f^=b
            n=atoms[b.bit_length()-1]
            if nodes[n][0]=='constant':target^=nodes[n][1]
            else:phase=op('^',phase,n)
        return op('^',phase,op('constant',target)) if target else phase
    # Rank proofs by marginal sampled coverage and Boolean circuit cost.
    masks=[]
    for proof in sorted(allproof):
        n=-1
        for f in proof:n=op('&',n,-expression(f))
        if sim(n)&sample:masks.append(n)
    @cache
    def cone(k):
        code,*xs=nodes[abs(k)]
        if code not in ('^','&'):return frozenset([abs(k)])
        return frozenset([abs(k)]).union(*(cone(x) for x in xs))
    used=set();out=[];live=sample
    while masks:
        n=max(masks,key=lambda k:(sim(k)&live).bit_count()/(1+len(cone(k)-used))**.5)
        if not sim(n)&live:break
        out.append(n);used.update(cone(n));live&=~sim(n);masks.remove(n)
    print('learned',d,'examples',min(count,len(sampled)),'proofs',len(allproof),'selected',len(out),'gates',len(used),'survive',live.bit_count(),'of',sample.bit_count(),flush=True)
    return nodes,out,live
