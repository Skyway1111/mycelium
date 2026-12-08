"""Exact carry-trace counts, checkpoint moments, and finite theorem checks."""
import argparse
import csv
import math
import sys
from functools import cache
from itertools import product

GOLD = 0x9e3779b97f4a7c15
K1 = 0xbf58476d1ce4e5b9
K2 = 0x94d049bb133111eb


def parameters(n, family):
    mask = (1 << n) - 1
    g = GOLD if family == "prod" else sum(1 << i for i in range(0, n, 2))
    return (30*n+32)//64, (27*n+32)//64, g & mask


def census(n, g, forced=()):
    """Return the coefficient list of the full-trace polynomial."""
    state = [[0]*(n+1) for _ in range(2)]
    state[0][0] = 1
    for i in range(n):
        bit = g >> i & 1
        new = [[0]*(n+1) for _ in range(2)]
        for d in range(i+1):
            new[bit][d+1] += state[bit][d]
            if i not in forced:
                ways = state[bit ^ 1][d]
                new[0][d] += ways
                new[1][d] += ways
        state = new
    return [x+y for x, y in zip(*state)]


def cube(n, g, d, index):
    """Lexicographically unrank an actual trace with d free coordinates."""
    @cache
    def count(i, c, k):
        if k < 0:
            return 0
        if i == n:
            return int(k == 0)
        if (g >> i & 1) == c:
            return count(i+1, c, k-1)
        return count(i+1, 0, k) + count(i+1, 1, k)
    assert 0 <= index < count(0, 0, d)
    free = base = c = 0
    for i in range(n):
        if (g >> i & 1) == c:
            free |= 1 << i
            d -= 1
        else:
            low_count = count(i+1, 0, d)
            c = int(index >= low_count)
            if c:
                index -= low_count
                base |= 1 << i
    return base, free


def checkpoint(n, g, ends, theta):
    x, y, start = 1., 0., 0
    power = lambda k: k**theta if k else 0
    for stop in ends:
        size = 1 << (stop-start)
        digit = (g >> start) & (size-1)
        x, y = (x*power(size-digit) + y*power(size-digit-1),
                x*power(digit) + y*power(digit+1))
        start = stop
    return (x+y)*2**((n-start)*theta)


def block_rate(length, theta):
    half = 1 << (length-1)
    u, v, w = (k**theta if k else 0 for k in (half, half-1, half+1))
    return math.log2((u+v+math.sqrt((u-v)**2+4*u*w))/2)/length


def check():
    for n in range(2, 13):
        a, _, _ = parameters(n, "prod")
        for family in ("prod", "alt"):
            _, _, g = parameters(n, family)
            hist = census(n, g)
            seen = [set() for _ in hist]
            for raw in range(1 << n):
                bmask = (raw ^ (raw+g)) & ((1 << n)-1)
                seen[n-bmask.bit_count()].add((bmask, raw & bmask))
            assert list(map(len, seen)) == hist
            for d, num in enumerate(hist):
                for j in range(num):
                    base, free = cube(n, g, d, j)
                    assert ((1 << n)-1 ^ free, base) in seen[d]
    for n in range(2,12):
        g=sum(1<<j for j in range(0,n,2))
        hist=census(n,g)
        bins=lambda a,b: math.comb(a,b) if a>=b>=0 else 0
        assert hist==[bins(n-d,d)+bins(n-1-d,d) for d in range(n+1)]
        for theta in (-2,-.9221710859,0,.6380702574,1):
            ends=range(1,n+1)
            value=checkpoint(n,g,ends,theta)
            assert math.isclose(value, max(checkpoint(n,k,ends,theta) for k in range(1<<n)))
    for l, blocks in ((1, 10), (2, 5), (3, 4), (4, 3)):
        m = 1 << (l-1)
        n = l*blocks
        ends = list(range(l, n+1, l))
        for theta in (0, .5, .6380702574, 1):
            best = max(checkpoint(n, g, ends, theta) for g in range(1 << n))
            testg = sum((m-(i%2)) << (i*l) for i in range(blocks))
            assert math.isclose(best, checkpoint(n, testg, ends, theta))
            u, v, w = (k**theta if k else 0 for k in (m, m-1, m+1))
            x = y = 1
            for _ in ends:
                x,y = u*(x+y), w*x+v*y
            assert math.isclose(best, x)
    # A relaxed trace with a mixed square for every missing internal/outgoing carry.
    for n in range(12, 65):
        a, _, _ = parameters(n, "alt")
        mask = (1 << n)-1
        for i in range(1, n+1):
            j = i-1
            g = 1 << j
            s = (j-a if i == n else i-a if i >= a else i+a)
            D = []
            traces = []
            for z, w in product(range(2), repeat=2):
                u = (z << j) | (w << s)
                v = (u+g) & mask
                D.append(((v ^ (v>>a))-(u ^ (u>>a))) & mask)
                carries = u ^ g ^ (u+g)
                traces.append(carries & ~(1 << i))
            assert len(set(traces)) == 1
            assert (D[0]-D[1]-D[2]+D[3]) & mask
    print("trace counts, unranking, checkpoint optima and missing-carry squares passed")


def rows():
    yield 'n stride d cubes unary_total xor_pair_total'.split()
    for n in [*range(12, 25), 64]:
        for family in ('prod', 'alt'):
            a, _, g = parameters(n, family)
            hist = census(n, g)
            high = [sum(v) for v in zip(*(census(n,g,(i,)) for i in range(a,n)))]
            pairs = [sum(v) for v in zip(*(census(n,g,(i,i+a)) for i in range(n-a)))]
            for d,num in enumerate(hist):
                if num:
                    yield n,family,d,num,num*d+high[d]-2*pairs[d],pairs[d]


def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    tstar = math.log2(2**(113/128)*(2**(113/128)-1))
    def entropy(x):
        if x==0 or x==.5:
            return 0
        p=x/(1-x)
        return (1-x)*(-p*math.log2(p)-(1-p)*math.log2(1-p))
    xs=[i/1000 for i in range(501)]
    fig,ax=plt.subplots(figsize=(7.8,3.9),layout='constrained')
    for theta,color,label in [(1,'#176653','Direct enumeration'),(tstar,'#8656a8','Critical per-cube cost'),(.5,'#2769a0','Balanced lists')]:
        ax.plot(xs,[entropy(x)+theta*x for x in xs],label=label,color=color,linewidth=2.3)
        saddle=(1-1/math.sqrt(1+4*2**theta))/2
        ax.scatter([saddle],[entropy(saddle)+theta*saddle],color=color,zorder=3,s=25)
    ax.axhline(113/128,linewidth=1,color='#293445',linestyle='--')
    ax.text(.005,.892,'113/128',fontsize=9,color='#293445')
    x=.216515072182
    ax.vlines(x,.50,113/128,linestyle=':',color='#69717b')
    ax.annotate('Direct cutoff 0.2165',xy=(x,.655),xytext=(.238,.590),
                arrowprops={'arrowstyle':'-','color':'#69717b'},fontsize=9)
    ax.set(xlim=(0,.5),ylim=(.5,1.025),xlabel='Free seed bits / word width',ylabel='Work exponent per word bit')
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.0),ncol=3,frameon=False,fontsize=9)
    for side in ('top','right'):ax.spines[side].set_visible(False)
    fig.savefig('saddle.png',dpi=165,facecolor='white')
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["check", "counts", "blocks", "plot"])
    args = p.parse_args()
    if args.action == "check":
        check()
    elif args.action == "plot":
        plot()
    elif args.action == "counts":
        csv.writer(sys.stdout,lineterminator="\n").writerows(rows())
    else:
        for l in (1,2,3,4,8,16):
            print(l, *(f"{block_rate(l,t):.9f}" for t in (0,.5,.6380702574,1)))
