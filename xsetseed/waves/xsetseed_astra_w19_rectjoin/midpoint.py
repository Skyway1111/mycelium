"""Scaled Gray-edge midpoints and a deterministic weighted rectangle set cover."""
from fractions import Fraction
from functools import cache
from itertools import product


TAU={7:Fraction(268,1000),8:Fraction(618,1000),9:Fraction(856,1000),
     10:Fraction(1056,1000),11:Fraction(1232,1000)}


def cap_cost(L):
    tau=TAU[L]
    variance=L-Fraction(21,25)
    minimum=2*variance-Fraction(59,25)
    cost=tau**2/(minimum*(1-(2*tau/minimum)**2))
    single=tau**2/(2*variance)
    pair=tau**2/variance-tau**4/(2*variance**2)
    return cost-single,cost-pair


def boundary(v,L):
    return (v & -v).bit_length()-1 if v else L-1


def score(v,z,L):
    mismatch=(v^(v>>1))^z
    return 5*(L-2*mismatch.bit_count())-3*(1-2*((mismatch>>boundary(v,L))&1))


def normalization(s,t,L):
    """Return input XOR, output XOR before shear, and the shared top-bit shear."""
    size=1<<L
    for width in (L-1,L-2):
        if width<1:continue
        low=(1<<width)-1
        if any((g&low) not in (0,low) for g in (s,t)):continue
        comp=[size-1 if g&low else 0 for g in (s,t)]
        d0,d1=s^comp[0],t^comp[1]
        if ((d0^d1)>>(L-2))&1:continue
        left=comp[0]^comp[1]
        return left,left^d0^d1,(d0>>(L-2))&1
    raise ValueError('stride blocks lack a common affine normalization')


def shear(v,L,active):
    return v^((active & (v>>(L-2)) & 1)<<(L-1))


def constant_neighbors(v,L):
    prefixes=[(1<<i)-1 for i in range(L+1)]
    j=boundary(v,L)+1
    return {v^k for k in prefixes}|{v^prefixes[j]^k for k in prefixes[j+1:]}


@cache
def dictionary(L,d,threshold):
    n=1<<L; size=n**d
    def blocks(x):return [(x>>(i*L))&(n-1) for i in range(d)]
    words=[blocks(x) for x in range(size)]
    local=[[score(v,z,L) for z in range(n)] for v in range(n)]
    universe=0
    for x,parts in enumerate(words):
        bmask=0
        for ys in product(*(constant_neighbors(v,L) for v in parts)):
            y=sum(a<<(i*L) for i,a in enumerate(ys))
            bmask|=1<<y
        universe|=bmask<<(size*x)
    candidates=[]
    for z in words:
        support=[x for x,v in enumerate(words) if sum(local[a][b] for a,b in zip(v,z))>=threshold]
        side=sum(1<<x for x in support)
        area=sum(side<<(size*x) for x in support)
        if area & universe:candidates.append((support,area&universe))
    sum1=sum(len(a) for a,_ in candidates);sum2=sum(len(a)**2 for a,_ in candidates)
    # Every nonempty support meets the diagonal of the normalized relation.
    weights=[sum1*sum2+size*(len(a)*sum2+len(a)**2*sum1) for a,_ in candidates]
    chosen=[]
    while universe:
        best=-1;gain=0
        for j,(_,edges) in enumerate(candidates):
            hits=(edges&universe).bit_count()
            if hits and (best<0 or hits*weights[best]>gain*weights[j]):best=j;gain=hits
        if best<0:
            # Finite thresholds above the minimum joint score need one universal key.
            return [[0] for _ in words]
        support,edges=candidates[best];chosen.append(support);universe&=~edges
    keys=[[] for _ in words]
    for label,support in enumerate(chosen):
        for x in support:keys[x].append(label)
    return keys


def cap_factor(params,threshold):
    L=params[0][0];d=len(params)
    if L<2 or any(l!=L for l,_,_ in params):raise ValueError('equal midpoint widths >=2 required')
    table=dictionary(L,d,threshold)
    norms=[normalization(s,t,L) for _,s,t in params]
    sides=[[],[]];mask=(1<<L)-1
    for raw in range(len(table)):
        left=right=0
        for i,(mx,my,active) in enumerate(norms):
            v=(raw>>(i*L))&mask
            left|=(v^mx)<<(i*L)
            right|=shear(v^my,L,active)<<(i*L)
        sides[0].append(table[left]);sides[1].append(table[right])
    return sides
