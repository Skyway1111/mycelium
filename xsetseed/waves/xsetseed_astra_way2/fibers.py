"""Fixed-point fibers and row-space linear-structure certificates."""
from design import *
import collections

def unmix(x,n,raw=False):
    m,a,b=parameters(n)
    def invsh(x,h):
        while h<n:
            x^=x>>h;h*=2
        return x
    if not raw:x=invsh(x*pow(K2,-1,1<<n)&m,b)
    return invsh(x*pow(K1,-1,1<<n)&m,a)

def span(vec):
    o=[0]
    for w in vec:o+=[x^w for x in o]
    return o

def bitsum(vec,mask):
    x=0
    while mask:
        low=mask&-mask;x^=vec[low.bit_length()-1];mask^=low
    return x

def fibers(n,k):
    qs=families(n,k)['lowH'];fr,unit=direct_cosets(qs,n);_,planted=make(n)
    mask,a,b=parameters(n);samples=min(256,1<<len(fr));q=1<<k
    ids=random.Random(8372+n+k).sample(range(1<<len(fr)),samples) if len(fr)<63 else []
    if not ids:
        rng=random.Random(8372+n+k);ids=list({rng.getrandbits(len(fr)) for _ in range(samples)})
    us=span(unit);tar=synd(pair(planted,n),qs)
    hist=collections.Counter();counts=collections.Counter();all_bijective=any_pivot=all_affine=walk_sol=affine_row_fibers=derivative_full_fibers=0
    def right(x):
        u=unmix(x,n)
        return (pair(u,n)>>n)&(q-1)
    for i in ids:
        base=bitsum(fr,i)
        h=[right(base^z) for z in us]
        syn=[a^b for a,b in enumerate(h)]
        hits=sum(s==tar for s in syn);hist[hits]+=1
        all_bijective+=len(set(syn))==q
        f0=h[0];diff=[v^f0 for v in h]
        all_affine+=all(z==bitsum([diff[1<<j] for j in range(k)],i) for i,z in enumerate(diff))
        coeff=syn.copy()
        for j in range(k):
            for z in range(q):
                if z>>j&1:coeff[z]^=coeff[z^(1<<j)]
        affine_row_fibers+=len(basis(coeff[z] for z in range(q) if z.bit_count()>=2))<k
        good=0; all_full=True
        for j in range(k):
            d=1<<j
            const=h[0]^h[d]
            rank=len(basis(h[z]^h[z^d]^const for z in range(q) if not z&d))
            good+=rank==0;all_full &= rank==k
        derivative_full_fibers+=all_full
        any_pivot+=good>0
        seen=set();z=0
        while z not in seen:
            seen.add(z);v=h[z]^tar
            if v==z:walk_sol+=1;break
            z=v
        counts[len(seen)]+=1
    return dict(n=n,k=k,fibers=len(ids),solutions=dict(sorted(hist.items())),permutations=all_bijective,
                affine_right=all_affine,has_constant_coordinate_derivative=any_pivot,
                any_affine_syndrome_row=affine_row_fibers,full_derivative_variation_every_direction=derivative_full_fibers,
                walks_hitting_fixedpoint=walk_sol,walk_queries=dict(sorted(counts.items())))

def structures(n,chart,all_dirs):
    qs,plant=make(n);m,a,b=parameters(n)
    table=[]
    for shift in range(0,2*n,8):
        table.append([synd(j<<shift,qs) for j in range(256)])
    def image(x):
        u=x if chart=='raw' else unmix(x,n,raw=chart=='yL')
        if chart=='xH':u=(u-G)&m
        p=pair(u,n);s=0
        for t in table:s^=t[p&255];p>>=8
        return s
    img=[image(x) for x in range(1<<n)] if n<=12 else None
    rng=random.Random(n+3671)
    def f(z):return img[z] if img else image(z)
    ranks=collections.Counter();unresolved=[]
    ds=range(1,1<<n) if all_dirs else [1<<j for j in range(n)]
    for d in ds:
        origin=f(0)^f(d);basis0={}
        for j in range(4*n+32):
            z=rng.getrandbits(n);v=f(z)^f(z^d)^origin
            while v:
                i=v.bit_length()-1
                if i not in basis0:basis0[i]=v;break
                v^=basis0[i]
            if len(basis0)==n:break
        r=len(basis0)
        if r<n and img:r=len(basis(f(z)^f(z^d)^origin for z in range(1<<n)))
        if r<n:unresolved.append([d,r])
        ranks[r]+=1
    return dict(n=n,chart=chart,all_directions=all_dirs,rank_histogram=ranks,below_full=unresolved)

if __name__=='__main__':
    import sys
    if sys.argv[1]=='structure':
        result=[structures(n,ch,n==12) for n in (12,16,20,24,64) for ch in ('raw','xL','xH','yL')]
    else:result=[fibers(n,k) for n in (12,16,20,24,64) for k in KS]
    print(json.dumps(result,indent=2))
