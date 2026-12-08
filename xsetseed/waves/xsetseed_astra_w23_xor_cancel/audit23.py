"""Integer audits of the conditional offset, rectangle law and two raw stride digits."""
from collections import defaultdict
from itertools import permutations, product
from random import Random
import numpy as np
from fixtures import audit, extremal_family, family, identity, random_gl, variants
from solve import CUT_BET, Elim, cut_for_mask, lin, shifts, window
from separation import phase_checks


def martingale():
    count = 0
    for k in range(1,10):
        N = 1 << k
        for up,down,den in (CUT_BET,(9,7,8)):
            score = []
            for z in range(N):
                active = z & (N//2-1)
                hits = (active & (z >> 1)).bit_count()
                t = active.bit_count()
                num = up**hits * down**(t-hits) * den**(k-1-t)
                score.append(num)
                g = cut_for_mask(z,k,(up,down,den))
                assert (1 << (g-k)) * den**(k-1) <= max(den**(k-1),num) < (2 << (g-k)) * den**(k-1)
            for delta in range(N):
                assert sum(score[x ^ ((x+delta)%N)] for x in range(N)) == N*den**(k-1)
                count += N
    print("arithmetic offset/mask pairs",count)


def span_basis(d):
    spaces = {frozenset({0}): ()}
    for v in range(1,1 << d):
        for s,basis in list(spaces.items()):
            if v not in s:
                spaces.setdefault(s | {x ^ v for x in s},basis+(v,))
    return list(spaces.values())


def restrict(row,basis):
    return sum(((row & x).bit_count() % 2) << i for i,x in enumerate(basis))


def modular(terms,du,dw,n):
    for s in range(1,1 << du):
        for t in range(1,1 << dw):
            coeff = sum(c for (a,b),c in terms.items() if a & s == s and b & t == t)
            if (coeff << (s.bit_count()+t.bit_count()-1)) % (1 << n): return False
    return True


def characters():
    rng = Random(0x23A42)
    matches = true = false = 0
    for n in range(3,17):
        for trial in range(160):
            du,dw = rng.randrange(1,5),rng.randrange(1,5)
            terms = defaultdict(int)
            sites = []
            for j in range(n):
                a,b = rng.randrange(1 << du),rng.randrange(1 << dw)
                A,B = ((a,b) if trial % 3 == 0 else (rng.randrange(1 << du),rng.randrange(1 << dw)))
                if trial % 4 == 0 and j < n-2: a = A = 0
                l,h = rng.randrange(2),rng.randrange(2)
                terms[a,b] += (1-2*l) << j
                terms[A,B] -= (1-2*h) << j
                sites.append((j,a,b,A,B,l,h))
            def D(x,y):
                return sum(((((A&x).bit_count() ^ (B&y).bit_count() ^ h)&1) -
                            (((a&x).bit_count() ^ (b&y).bit_count() ^ l)&1)) << j for j,a,b,A,B,l,h in sites)
            base = D(0,0)
            brute = all((D(x,y)-D(x,0)-D(0,y)+base) % (1 << n) == 0
                        for x in range(1,1<<du) for y in range(1,1<<dw))
            assert brute == modular(terms,du,dw,n)
            A = [sum((((a>>i)&1) << j) | (((aa>>i)&1) << (n+j)) for j,a,b,aa,bb,l,h in sites) for i in range(du)]
            B = [sum((((b>>i)&1) << j) | (((bb>>i)&1) << (n+j)) for j,a,b,aa,bb,l,h in sites) for i in range(dw)]
            phase = [1-2*l for j,a,b,aa,bb,l,h in sites] + [1-2*h for j,a,b,aa,bb,l,h in sites]
            checks = phase_checks(n,list(range(2*n)),A,B)
            assert brute == all(sum(c*x for c,x in zip(row,phase)) % (1 << n) == 0 for row in checks)
            matches += 1
            true += brute
            false += not brute
    print("modular mixed-derivative comparisons",matches,"separable",true,"inseparable",false)


def monomials():
    trials = rectangles = 0
    for d in range(1,4):
        space = span_basis(d)
        for pi in permutations(range(d)):
            for z in range(1 << d):
                active = sum(j != k or (z >> j) & 1 for j,k in enumerate(pi))
                best = 2*d
                for U,V in product(space, repeat=2):
                    C = defaultdict(int)
                    for j,k in enumerate(pi):
                        a,b = restrict(1 << k,U),restrict(1 << j,V)
                        if a and b:
                            C[a,b] += (1 << j) - ((1-2*((z>>j)&1)) << k)
                    if not any(C.values()):
                        codim = 2*d-len(U)-len(V)
                        assert codim >= active
                        best = min(best,max(d-len(U),d-len(V)))
                    rectangles += 1
                assert best == (active+1)//2
                trials += 1
    print("exact monomial minimax instances",trials,"affine direction pairs",rectangles)


def matrices():
    rng = Random(0x23A138)
    totals = [0]*4
    fixtures = subsets = 0
    def check(n,U,V):
        nonlocal fixtures, subsets
        R = family(n,U,V,rng)
        counts = audit(n,U,V,R)
        for j,count in enumerate(counts): totals[j] += count
        g = len(U)
        for S in (U,V):
            masks = list(range(1 << g)) if g <= 6 else [rng.getrandbits(g) for _ in range(80)]
            for mask in masks:
                assert len(Elim([s & mask for s in S]).order) == mask.bit_count()
                subsets += 1
        fixtures += 1
    gl2 = [list(c) for c in permutations((1,2,3),2)]
    for U,V in product(gl2,repeat=2): check(12,U,V)
    for n in (16,24,64,96,128,192):
        g = round(n*13/64)
        if n//2-2*g == 1: g -= 1
        for U,V in variants(g).values(): check(n,U,V)
        for _ in range(3): check(n,random_gl(g,rng),random_gl(g,rng))
    caps = 0
    for n in [*range(4,34,2),64,96,128,192]:
        g,R = extremal_family(n,rng)
        assert g == n//3
        for j,count in enumerate(audit(n,identity(g),identity(g),R)): totals[j] += count
        if n == 64:
            w = n//2
            weights = [sum(((x >> i) % (1 << w)).bit_count() for x in R[j:j+w])
                       for i in (0,w) for j in (0,w)]
            print("native maximal terminal width",g,"quadrant one counts",*weights)
        fixtures += 1
        caps += 1
    print("maximum-width dense fixtures",caps)
    print("matrix fixtures",fixtures,"cyclic windows",totals[0],"quadrants",totals[1],
          "bottom-prefix ranks",totals[2],"terminal ranks",totals[3],"row subset checks",subsets)


def stride_cells():
    points = good_points = 0
    for n in (8,10,12):
        N = 1 << n
        a,_ = shifts(n)
        e,d = min(a,n-a),2
        raw = np.arange(N,dtype=np.int64)
        v = raw ^ (raw >> a)
        m = (1 << e)-1
        for G in range(N):
            _,_,(_,lo0,hi0,lo1,hi1) = window(n,G,(e,d))
            u = (raw+G) % N
            w = u ^ (u >> a)
            x,y = raw % (1<<d),(raw >> a) % (1<<d)
            good = (x >= lo0) & (x < hi0) & (y >= lo1) & (y < hi1)
            assert not np.any(((w ^ v) & (m ^ ((1 << d)-1)))[good])
            points += N
            good_points += int(good.sum())
    print("two-window physical stride/seed points",points,"regular",good_points,"exceptional",points-good_points)


if __name__ == '__main__':
    martingale()
    characters()
    monomials()
    matrices()
    stride_cells()
