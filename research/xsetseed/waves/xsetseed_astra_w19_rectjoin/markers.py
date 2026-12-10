"""Exact low-word neighborhoods and an exhaustive census of the two endpoint markers."""
from argparse import ArgumentParser
from functools import cache
from collections import Counter
from itertools import product


@cache
def differences(length, delta):
    """XOR masks of two length-bit words at modular difference delta."""
    size = 1 << length
    return frozenset(x ^ ((x + delta) % size) for x in range(size))


@cache
def neighborhood(length, delta):
    size = 1 << length
    return frozenset().union(*(differences(length, (delta + k) % size) for k in (-1, 0, 1)))


def marker(length, first, second):
    size = 1 << length
    choices = [(0, (second-first) % size), (size-1, (-second-first-1) % size)]
    word, delta = min(choices, key=lambda item: len(neighborhood(length, item[1])))
    return word, frozenset(x ^ word for x in neighborhood(length, delta))


@cache
def transitions(s,t):
    table=[]
    for subset in range(16):
        out=[0]*4
        for state in range(4):
            if not subset>>state&1:continue
            for x,y in product((0,1), repeat=2):
                u=x+s+(state&1);v=y+t+(state>>1)
                out[2*(x^y)+((u^v)&1)] |= 1<<((u>>1)|((v>>1)<<1))
        table.append(out)
    return table


@cache
def minimum(length,first,second):
    # Prepend low columns to suffixes. Componentwise dominance holds under all
    # future nonnegative transfers. Keep a real left-word witness for each vector.
    current={(0,)+(1,)*15:0}
    for i in reversed(range(length)):
        table=transitions((first>>i)&1,(second>>i)&1)
        next_words={}
        for v,word in current.items():
            for x in (0,1):
                w=tuple(v[r[2*x]]+v[r[2*x+1]] for r in table)
                if any(all(a<=b for a,b in zip(u,w)) for u in next_words):continue
                next_words={u:j for u,j in next_words.items() if not all(a<=b for a,b in zip(w,u))}
                next_words[w]=(word<<1)|x
        current=next_words
    return min((v[15],word) for v,word in current.items())


@cache
def best_marker(length,first,second):
    size=1<<length
    cheap,near=marker(length,first,second)
    if len(near)==length+1:return cheap,near
    count,word=minimum(length,first,second)
    if count==len(near):return cheap,near
    near=frozenset(((x+first+c)^((x^word)+second+e))%size
                   for x in range(size) for c,e in product((0,1),repeat=2))
    assert len(near)==count
    return word,near


def histogram(length):
    # d=t-s and e=-t-s-1 always have opposite parity. Every such ordered
    # pair has exactly two preimages, by solving the equation for 2s modulo N.
    size = 1 << length
    # Counting by carry subsets avoids materializing all masks at large lengths.
    counts = [Counter(), Counter()]
    for delta in range(size):
        counts[delta & 1][degree(length, delta)] += 1
    out = Counter()
    for a, na in counts[0].items():
        for b, nb in counts[1].items():
            out[min(a, b)] += 4 * na * nb
    assert sum(out.values()) == size**2
    return out


def degree(length, delta):
    # Three adjacent arithmetic differences have their carries entering bit
    # zero in {-1,0,1}. Each subsequent observed xor bit specifies the parity
    # of (stride digit + carry), and the raw bit supplies both possible exits.
    counts = {(-1, 0, 1): 1}
    for i in range(length):
        bit = (delta >> i) & 1
        nxt = {}
        for states, count in counts.items():
            for symbol in (0, 1):
                exits = tuple(sorted({(v+bit+c)//2 for c in states
                                      if (bit+c) % 2 == symbol for v in (0, 1)}))
                if exits:
                    nxt[exits] = nxt.get(exits, 0) + count
        counts = nxt
    return sum(counts.values())


@cache
def rows(length, s, t):
    size = 1 << length
    if length>=2:
        from midpoint import normalization,shear,constant_neighbors
        try:left,right,active=normalization(s,t,length)
        except ValueError:pass
        else:return [sum(1<<(shear(y,length,active)^right) for y in constant_neighbors(x^left,length))
                     for x in range(size)]
    return raw_rows(length,s,t)


def raw_rows(length,s,t):
    size=1<<length
    offsets = list(product((s,s+1),(t,t+1)))
    return [sum(1 << w for w in {((x+i)^((v^x)+j)) % size for x in range(size)
                                  for i,j in offsets}) for v in range(size)]


def check():
    for length in range(1, 6):
        size = 1 << length
        hist = Counter()
        for d in range(size):
            assert degree(length,d) == len(neighborhood(length,d))
        for s,t in product(range(size), repeat=2):
            relation = raw_rows(length,s,t)
            assert rows(length,s,t)==relation
            degree_min,raw=minimum(length,s,t)
            assert degree_min==relation[raw].bit_count()==min(r.bit_count() for r in relation)
            z,near=best_marker(length,s,t)
            assert relation[z]==sum(1<<w for w in near) and len(near)==degree_min
            assert all((r >> w) & 1 == (relation[w] >> v) & 1
                       for v, r in enumerate(relation) for w in range(size))
            v, neighbors = marker(length,s,t)
            assert relation[v] == sum(1 << w for w in neighbors)
            hist[len(neighbors)] += 1
        assert hist == histogram(length)
    print('direct raw-word and transposed neighborhood checks passed through L=5')


if __name__ == '__main__':
    cli = ArgumentParser()
    cli.add_argument('--check', action='store_true')
    cli.add_argument('--max-length', type=int, default=12)
    args = cli.parse_args()
    if args.check:
        check()
    else:
        print('L,ordered_patterns,qualified,degree_min,degree_max,qualifying_degrees')
        for L in range(2, args.max_length+1):
            h = histogram(L)
            good = sorted(k for k in h if k**5 < 1 << (2*L))
            print(L, sum(h.values()), sum(h[k] for k in good), min(h), max(h),
                  '/'.join(f'{k}x{h[k]}' for k in good), sep=',')
