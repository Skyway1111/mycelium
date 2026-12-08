"""Exact word, carry, row-space and shift-ratio checks for Wave 10B."""
import argparse
from fractions import Fraction as Q
from itertools import combinations
from math import ceil, log2
from random import Random

GAMMA = log2(3.295845387444707) - 1


def chart_saving(alpha, beta):
    f = 1 // beta
    tail = 1 - f * beta
    if alpha <= (f + 2) * tail:
        return alpha / (f + 2)
    return (alpha - tail) / (f + 1)


def bad_measure(alpha, P, S):
    if P <= 1 - alpha:
        return S
    return sum(max(0, min(S, 1 - j * alpha) - max(0, P - j * alpha))
               for j in range(1, ceil(1 / alpha)))


def forward_phase(alpha, beta):
    if beta >= Q(1, 2):
        one, P, S = forward_phase(alpha,0)
        return min((1.,1,1),(one+2*(1-beta),P,S))
    lo = Q(1, 2) + beta
    points = {lo, 1, 1 - alpha}
    for j in range(ceil(1 / alpha) + 1):
        points.update((j * alpha, 2 * beta + j * alpha,
                       (1 + 2 * beta + j * alpha) / 2))
    def cost(P):
        S = 1 + 2 * beta - P
        return float(P) + GAMMA * float(bad_measure(alpha, P, S)), P, S
    return min(cost(P) for P in points if lo <= P <= 1)


def phase_rows():
    print('a_over_64,b_over_64,inverse,forward,upper,forward_P_over_64')
    for a, b in [(30, 1), (30, 4), (30, 8), (30, 15), (30, 27),
                 (30, 30), (30, 31), (30, 32), (30, 40), (30, 59),
                 (8, 8), (8,62), (2,61), (48, 4), (63, 63)]:
        E = 1 - chart_saving(Q(a, 64), Q(b, 64))
        F, P, _ = forward_phase(Q(a, 64), Q(b, 64))
        print(f'{a},{b},{float(E):.9f},{F:.9f},{min(float(E), F):.9f},{64*P}')


def rank(words):
    basis = {}
    for w in words:
        while w:
            j = w.bit_length()
            if j not in basis:
                basis[j] = w
                break
            w ^= basis[j]
    return len(basis)


def ash(x, s):
    return x ^ (x >> s)


def undo(x, s):
    y = x
    while x >> s:
        x >>= s
        y ^= x
    return y


def indices(x):
    while x:
        bit = x & -x
        yield bit.bit_length() - 1
        x ^= bit


def carry_count(A, B, q):
    return sum(((A % (1 << j)) + (B % (1 << j))) >> j for j in range(1, q))


def carry_selections():
    tot = 0
    for q in range(2, 11):
        for z in range(1 << q):
            support = list(indices(z))
            for s in range(1, len(support) // 2 + 1):
                best = q
                for chosen in combinations(support, s):
                    A = sum(1 << j for j in chosen)
                    B = z ^ A
                    cost = carry_count(-A, -B, q)
                    assert cost == q - 1 - max((A & -A).bit_length()-1,
                                               (B & -B).bit_length()-1)
                    best = min(cost, best)
                    tot += 1
                assert best == q - 1 - support[-s]
    for q in range(2, 9):
        for A in range(1, 1 << q):
            for B in range(1, 1 << q):
                v = max((A & -A).bit_length()-1, (B & -B).bit_length()-1)
                assert carry_count(A, B, q) + carry_count(-A, -B, q) >= q - 1 - v
    return tot


def phase_check():
    cases = 0
    for n in range(12, 25):
        for a in range(1, n):
            for b in range(1, n):
                x = n * chart_saving(Q(a,n), Q(b,n))
                actual = n
                for k in range(n + 1):
                    covered = set()
                    for j in range(0, n, b):
                        covered.update(range(max(0, n-k-j), n-j))
                    actual = min(actual, max(n-k, min(n, n+len(covered)-a)))
                    if k <= b:
                        assert len(covered) == (n // b)*k + min(k, n % b)
                assert actual == ceil(n-x)
                if 2*b < n:
                    for P in range((n+1)//2+b, n+1):
                        S = n+2*b-P
                        direct = sum(i + ((n-1-i)//a)*a >= P for i in range(S))
                        assert n*bad_measure(Q(a,n), Q(P,n), Q(S,n)) == direct
                cases += 1
    return cases


def row_geometry():
    # Monic irreducibles over F2, degree d. The orbit check below
    # verifies that these choices have no proper invariant subspace.
    lows = {6:3, 7:3, 8:0x1b, 9:0x11, 10:9, 11:5, 12:0x53}
    count = 0
    for d, low in lows.items():
        B = 1 << d
        def T(v):
            return ((v << 1) & (B-1)) ^ (low if v & (B >> 1) else 0)
        for v in range(1, B):
            cur = v
            orbit = []
            for _ in range(d):
                orbit.append(cur)
                cur = T(cur)
            assert rank(orbit) == d
        for h in range(1, d):
            A = [1 << j for j in range(h)]
            all_cols = A + [v << d for v in A] + [v | (v << d) for v in A]
            all_cols += [v | (T(v) << d) for v in A]
            assert rank(all_cols) == 2*h+1
            assert rank(A + [T(v) for v in A]) == h+1
            count += 1
    return count


def avalanche(n, a, b):
    k = max(1, a//4)
    j = n-k
    w = undo(1 << j, b)
    r = (w & -w).bit_length()-1
    assert r < min(a, n-a)
    N = 1 << n
    goal = N-1-(1 << r)
    modulus = N >> r
    K1 = (w >> r) * pow(ash(goal,a) >> r, -1, modulus) % modulus
    if r:
        K1 |= N//2
    K2 = 1 + N//2
    assert (((ash((K1*ash(goal,a)) % N,b))*K2) % N) == (1 << j)
    return r


def cube_census(n, G):
    # Retain the final carry so every active coordinate is pinned.
    levels = {(0,0): 1}
    for j in range(n):
        g = (G >> j) & 1
        nxt = {}
        for (c,f), count in levels.items():
            outcomes = [(g,f+1)] if c == g else [(0,f),(1,f)]
            for out in outcomes:
                nxt[out] = nxt.get(out,0) + count
        levels = nxt
    hist = {}
    for (_,f), count in levels.items():
        hist[f] = hist.get(f,0) + count
    assert sum(v*(1<<f) for f,v in hist.items()) == 1<<n
    return hist


def sample_cubes(n, a, rng):
    N = 1 << n
    mask = N-1
    for G in [0, mask, N//2, mask//3, rng.randrange(N), rng.randrange(N)]:
        histogram = cube_census(n, G)
        if n <= 16:
            counts = {}
            for u in range(N):
                z = u ^ (u+G)
                counts[z] = counts.get(z,0)+1
            direct = {}
            for H in counts.values():
                assert H and H & (H-1) == 0
                f = H.bit_length()-1
                direct[f] = direct.get(f,0)+1
            assert histogram == direct
        for _ in range(100):
            u = rng.randrange(N)
            z = u ^ ((u+G) & mask)
            # Fix the top raw bit if its XOR mask bit is active.
            free = list(indices(mask ^ z))
            T = rng.randrange(len(free)+1)
            toggle = sum(1<<j for j in rng.sample(free,T))
            D = lambda v: (ash((v+G)&mask,a)-ash(v,a)) & mask
            base = u & z
            pred = D(base) + sum(D(base+(1<<j))-D(base)
                                 for j in indices((u^toggle) & (mask^z)))
            assert pred & mask == D(u^toggle)


def moment_check(n):
    def weight(hist):
        return tuple(sum(c << (f//2) for f,c in hist.items() if f%2==i) for i in (0,1))
    def nonnegative(a,b):
        if a>=0 and b>=0: return True
        if a<=0 and b<=0: return a==b==0
        return a*a>=2*b*b if a>=0 else 2*b*b>=a*a
    prev,cur=(1,0),(2,0)
    for _ in range(1,n):
        prev,cur=cur,(cur[0]+2*prev[1],cur[1]+prev[0])
    alt=sum(1<<i for i in range(0,n,2))
    assert weight(cube_census(n,alt))==cur
    for g in range(1<<n):
        a,b=weight(cube_census(n,g))
        assert nonnegative(cur[0]-a,cur[1]-b)
    return cur


def partial_rows():
    trials=0
    rng=Random(932)
    for n in range(12,25):
        def half():
            rows=[1<<i for i in range(n)]
            for _ in range(8*n):
                i,j=rng.sample(range(n),2)
                rows[i]^=rows[j]
            return rows
        L,R=half(),half()
        rows=[x|(y<<n) for x,y in zip(L,R)]
        for s in range(n+1):
            kept=rows[:n-s]
            for k in range(n+1):
                l=[1<<i for i in range(n-k)]
                r=[x<<n for x in l]
                assert 2*n-rank(kept+l)==2*n-rank(kept+r)==s+k
                c=2*n-rank(kept+l+r)
                assert (n+s-2*(k+s)+c)+(k+s-c)==n-k
                trials+=1
    return trials


def sharp_derivatives(n):
    a,b=(30*n+32)//64,(27*n+32)//64
    L=n-a-b
    if L<2: return
    r=L-1
    mask=(1<<n)-1
    H=1<<(n-1)
    def F(u,k2):
        y=(ash(u,a)*(1+H))&mask
        return (ash(y,b)*k2)&mask
    step=1<<r
    k2=1+H
    residual=F(H+step,k2)-F(H,k2)-F(step,k2)+F(0,k2)
    assert residual&((1<<(L+1))-1)==1<<L
    step=1<<(r-1)
    k2=3+H
    residual=F(H+step,k2)^F(H,k2)^F(step,k2)^F(0,k2)
    assert residual&((1<<(L+1))-1)==1<<L


def make_plot(path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    grid = np.arange(1, 101)/101
    z = np.empty((len(grid),len(grid)))
    for i,alpha in enumerate(grid):
        for j,beta in enumerate(grid):
            z[i,j] = min(1-chart_saving(alpha,beta),forward_phase(alpha,beta)[0])
    fig, ax = plt.subplots(figsize=(7.0,5.3), layout='constrained')
    im = ax.pcolormesh(grid, grid, z, shading='nearest', cmap='viridis_r',
                       vmin=.5, vmax=1)
    ax.set(xlabel='Second shift  β = b/n', ylabel='First shift  α = a/n',
           title='Proved uniform-target running-time bounds', aspect='equal')
    ax.scatter([27/64],[30/64],s=55,facecolors='white',edgecolors='black')
    ax.annotate('Minecraft   113/128',(27/64,30/64),xytext=(8,9),
                textcoords='offset points',color='white',
                bbox=dict(boxstyle='round,pad=.22',fc='#222',ec='none',alpha=.88))
    fig.colorbar(im, ax=ax, label=r'Exponent $E$ in $O^*(2^{En})$')
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['check','phase','plot'])
    parser.add_argument('output', nargs='?', default='phase.png')
    args = parser.parse_args()
    if args.mode == 'phase':
        phase_rows()
    elif args.mode == 'plot':
        make_plot(args.output)
    else:
        print('shift pairs', phase_check())
        print('selected disjoint splits', carry_selections())
        print('four-list dimensions', row_geometry())
        print('partial-row rank triples',partial_rows())
        print('max square-root moment, n=12, coefficients in 1,sqrt(2)',moment_check(12))
        rng = Random(413)
        for n in range(12,25):
            a,b = (30*n+32)//64, (27*n+32)//64
            r = avalanche(n,a,b)
            sample_cubes(n,a,rng)
            sharp_derivatives(n)
            ntrace = sum(cube_census(n, sum(1<<i for i in range(0,n,2))).values())
            print(f'n={n} avalanche={n-1}/{n} valuation={r} trace_example={ntrace}')
        for n in (64,128,192,256,320):
            sharp_derivatives(n)


if __name__ == '__main__':
    main()

