from itertools import combinations
from math import log2
import json


def undo(x, shift, n):
    jump = shift
    while jump < n:
        x ^= x >> jump
        jump *= 2
    return x


def completion_set(z, n, b, k):
    low_w = z ^ (z >> b)
    return {(-undo(low_w | (t << (n-k)), b, n)) % (1 << n)
            for t in range(1 << k)}


def audit_width(n):
    a, b = (30*n+32)//64, (27*n+32)//64
    k = max(1, (8*n+32)//64)
    m = 1 << (n-k)
    s1, s2 = n-k-b, max(0, n-k-2*b)
    upper2 = n-2*b
    radius = 2*((1 << (n-a))-1)
    stride = (1 << n)-radius-1
    free = [i for i in range(min(s1, n-a)) if not (s2 <= i < upper2)]
    labels = sorted(sum(1 << j for j in bits)
                    for count in range(len(free)+1) for bits in combinations(free, count))
    sets = [completion_set(z,n,b,k) for z in labels]
    wordmask = (1 << n)-1
    true_count = 0
    for i, high in enumerate(sets):
        for j, low in enumerate(sets):
            accepts = any(((h-l-stride+radius) & wordmask) <= 2*radius
                          for h in high for l in low)
            assert accepts == (i > j), (n,k,i,j)
            true_count += accepts
    union = {v % m for group in sets[:1 << k] for v in group}
    assert len(union) == 1 << (2*k)
    pair_sumset = None
    if n-k-2*b >= 0:
        right = completion_set(((1 << k)-1) << s2,n,b,k)
        pair_sumset = len({(r-l)%m for r in right for l in sets[0]})
        assert pair_sumset == 1 << (2*k)
    return dict(n=n,k=k,labels=len(labels),triangle_ones=true_count,
                opposite_mask_reduced_sumset=pair_sumset,explicit_union=len(union))


def quotient_graph(groups_b,groups_c,d):
    B = range(d*groups_b)
    C = range(d*groups_c)
    cells = [(i,j) for i in range(groups_b) for j in range(groups_c)]
    edges = {(b,c) for b in B for c in C if b % d == c % d}
    bc,ab,ac = set(),set(),set()
    wedge = hits = 0
    for i,j in cells:
        left = range(i*d,(i+1)*d)
        right = range(j*d,(j+1)*d)
        for b in left:
            for c in right:
                wedge += 1
                bc.add((b,c))
                hits += (b,c) in edges
        for b in B:
            if any((b,c) in edges for c in right):ab.add((i,j,b))
        for c in C:
            if any((b,c) in edges for b in left):ac.add((i,j,c))
    assert len(bc) == len(B)*len(C) == wedge and len(edges) == hits == len(cells)*d
    assert len(ab) == len(cells)*len(B) and len(ac) == len(cells)*len(C)
    return dict(cells=len(cells),long_keys=len(B),short_keys=len(C),side_incidences=len(cells)*d,
                cover=len(edges),triangles=hits,unmasked_BC=len(bc),unmasked_AB=len(ab),unmasked_AC=len(ac))


def bisect_sign(fn,low,high):
    for _ in range(90):
        mid = (low+high)/2
        if fn(mid)>0:high=mid
        else:low=mid
    return high


def rect(x,y,z):
    small,mid,large = sorted([x,y,z])
    table = [(0,2),(.321334,2),(.33,2.000100),(.34,2.000600),(.35,2.001363),
             (.4,2.009541),(.45,2.023788),(.5,2.042994),(.527661,2.055322),
             (.55,2.066134),(.6,2.092631),(.65,2.121734),(.7,2.153048),(.75,2.186210),
             (.8,2.220929),(.85,2.256984),(.9,2.294209),(.95,2.332440),(1,2.371552)]
    if mid == 0:return large
    ratio = small/mid
    for (a,p),(b,q) in zip(table,table[1:]):
        if ratio <= b:
            return large-mid+mid*(p+(q-p)*(ratio-a)/(b-a))
    raise ValueError(ratio)


def exponents():
    lam = bisect_sign(lambda x:x**4-3*x**3-2*x-4,3,4)
    gamma = log2(lam)-1
    k = (64-8*gamma)/7
    h = 64-k
    q = h-30-4*gamma
    B,C = 30+q-k,q-k
    w = 34+3*k
    d = w-h
    A = h-d
    sigma = -log2(29615/32768)/6
    assert abs(B+C-w)<1e-10
    def abfk(o):
        return bisect_sign(lambda t:t-rect(t-h,2*h-t,h+o-t),max(h,o),h+o/2)
    bp = {}
    for omega in [2,2.371552]:
        bp[str(omega)] = max(2*omega*h/(omega+1),(3*(omega-1)*h+(3-omega)*h)/(omega+1))
    return dict(k=k,q=q,anchors=h,cover=h,coarse=w,masked=h,log_degree=d,
                cells=A,long_keys=B,short_keys=C,product_AB=A+B,product_AC=A+C,
                real_lower_BC=w,real_lower_AB=w-2*k+30,real_lower_AC=h+gamma*(10-k),
                conditional_sparse_incidence=64-30/(4-sigma),
                masked_product_if_balanced_omega2=4*h/3,BC_ABFK_omega2=h+w/3,
                BC_ABFK_WXXZ_tile_bound=abfk(w),bpwz=bp,
                rank_bits_at_balance=64-27-2*k,mean_sparse_block_k=30/(4-sigma),
                clipped_k_cap=(30*.75+10*sigma)/2,
                clipped_delta=1-7.5/((30*.75+10*sigma)/2),collision_saving=sigma)


if __name__ == "__main__":
    print(json.dumps(dict(exponents=exponents(),abstract_graph=quotient_graph(16,8,4),
                          widths=[audit_width(n) for n in range(12,25)]),indent=2))

