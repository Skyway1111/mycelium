"""Whole long-prefix cubes, physical short fibers and a straight-line Boolean circuit."""
import csv
import random
import sys
from collections import Counter
from functools import reduce
from itertools import combinations
import numpy as np

SEED = 0x61b984c9b31eec45
G = 0x9e3779b97f4a7c15
K1 = 0xbf58476d1ce4e5b9
K2 = 0x94d049bb133111eb


def matrix(n, rng):
    rows = [1 << i for i in range(n)]
    for _ in range(6*n):
        i, j = rng.sample(range(n), 2)
        rows[i] ^= rows[j]
    return rows


def transform(values):
    data = values.copy()
    step = 1
    while step < len(data):
        blocks = data.reshape(-1, 2*step)
        blocks[:, step:] ^= blocks[:, :step]
        step *= 2
    return data


def spectrum(values):
    anf = transform(values)
    assert np.array_equal(transform(anf), values)
    nz = np.flatnonzero(anf)
    return (max((int(j).bit_count() for j in nz), default=-1),
            len(nz), sum(int(anf[j]).bit_count() for j in nz))


def insert(basis, word):
    while word:
        j = word.bit_length()-1
        if j not in basis:
            basis[j] = word
            break
        word ^= basis[j]


def physical_tree(values, valid, n, target, high_first=False):
    """Exact affine-hull pruning with precomputed hulls on a low-z-first trie."""
    cube_stats = []
    widths = Counter()
    expected_numerator = visits = 0
    answers = []
    denominator = 1 << n

    def visit(y, use, prefix, depth, parent_full):
        nonlocal expected_numerator, visits
        widths[depth] += 1
        full = bool(np.all(use))
        if full and not parent_full:
            cube_stats.append((len(y), *spectrum(y)))
        if len(y) == 1:
            return int(y[0]), {}, (prefix, None, None)
        children = []
        for b in range(2):
            section = slice(b*len(y)//2, (b+1)*len(y)//2) if high_first else slice(b,None,2)
            bit = len(y).bit_length()-2 if high_first else depth
            if np.any(use[section]):
                children.append(visit(y[section], use[section], prefix | b << bit, depth+1, full))
        origin, basis, _ = children[0]
        basis = dict(basis)
        for other, sub, _ in children[1:]:
            insert(basis, origin ^ other)
            for word in sub.values():
                insert(basis, word)
        expected_numerator += len(children) << len(basis)
        return origin, basis, (None, children, None)

    def query(node):
        nonlocal visits
        origin, basis, (leaf, children, _) = node
        visits += 1
        word = target ^ origin
        for i in sorted(basis, reverse=True):
            if word >> i & 1:
                word ^= basis[i]
        if word:
            return
        if children is None:
            answers.append(leaf)
        else:
            for child in children:
                query(child)

    root = visit(values, valid, 0, 0, False)
    query(root)
    assert sorted(answers) == list(np.flatnonzero(valid & (values == target)))
    return (len(cube_stats), max(s[0] for s in cube_stats),
            max(s[1] for s in cube_stats), sum(s[3] for s in cube_stats),
            '/'.join(str(widths[i]) for i in sorted(widths)),
            denominator + expected_numerator, visits, len(answers))


class Circuit:
    def __init__(self, q):
        self.q = q
        self.ops = [None]*(q+2)
        self.cache = {}

    def gate(self, op, a, b):
        a, b = sorted((a, b))
        if op == '&':
            if a == 0 or a == b:
                return a
            if a == 1:
                return b
        else:
            if a == 0:
                return b
            if a == b:
                return 0
        key = (op, a, b)
        if key not in self.cache:
            self.cache[key] = len(self.ops)
            self.ops.append(key)
        return self.cache[key]

    def wordxor(self, a, b):
        return [self.gate('^', x, y) for x, y in zip(a, b)]

    def shiftxor(self, a, s):
        return self.wordxor(a, a[s:] + [0]*s)

    def add(self, a, b):
        carry, out = 0, []
        for x, y in zip(a, b):
            t = self.gate('^', x, y)
            out.append(self.gate('^', t, carry))
            carry = self.gate('^', self.gate('&', x, y), self.gate('&', t, carry))
        return out

    def mul(self, a, k):
        out = [0]*len(a)
        for j in range(len(a)):
            if k >> j & 1:
                out = self.add(out, [0]*j + a[:len(a)-j])
        return out

    def cone(self, results):
        live = set(results)
        for i in range(len(self.ops)-1, self.q+1, -1):
            if i in live:
                live.update(self.ops[i][1:])
        return sorted(live)

    def stats(self, results, probes):
        live = self.cone(results)
        last = {i:len(self.ops) for i in results}
        fan = Counter()
        for i in live:
            if self.ops[i]:
                for child in self.ops[i][1:]:
                    last[child] = max(i, last.get(child, 0))
        peak = current = 0
        active = {}
        for i in live:
            op = self.ops[i]
            if op:
                kind, u, v = op
                active[i] = active[u] & active[v] if kind == '&' else active[u] ^ active[v]
                fan[kind] += 1
                for child in {u, v}:
                    if last[child] == i:
                        del active[child]
                        if child >= 2:
                            current -= 1
            elif i <= 1:
                active[i] = (1 << len(probes))-1 if i else 0
            else:
                active[i] = sum(((z >> (i-2)) & 1) << j for j,z in enumerate(probes))
            if i >= 2:
                current += 1
            peak = max(peak, current)
        return fan['^'], fan['&'], peak, [active[i] for i in results]


def restricted_degree(values, valid, n, lower):
    """RM dual erasure test for simultaneous extension of all syndrome rows."""
    width = len(valid)
    q = width.bit_length()-1
    full = (1<<width)-1
    def pack(a):
        return int.from_bytes(np.packbits(a,bitorder='little').tobytes(), 'little')
    outside = full ^ pack(valid)
    coords = np.arange(width,dtype=np.uint64)
    variables = [pack((coords>>j)&1) for j in range(q)]
    outputs = [pack(((values>>j)&1)*valid) for j in range(n)]
    for degree in range(lower, min(q, int(valid.sum()).bit_length()-1)):
        # A nonzero residual in the n syndrome bits witnesses non-extendibility.
        pivots = {}
        fail = False
        for weight in range(q-degree):
            for subset in combinations(variables, weight):
                ev = reduce(int.__and__, subset, full)
                row = ev & outside
                syndrome = sum(((ev&o).bit_count()&1)<<j for j,o in enumerate(outputs))
                while row:
                    index = row.bit_length()
                    if index not in pivots:
                        pivots[index] = row, syndrome
                        break
                    v, s = pivots[index]
                    row ^= v
                    syndrome ^= s
                if not row and syndrome:
                    fail = True
                    break
            if fail:
                break
        if not fail:
            return degree
    return min(q, int(valid.sum()).bit_length()-1)


def carry_paths(n, u, v, vh, b):
    mask = (1 << n)-1
    y, yh = (v*K1)&mask, (vh*K1)&mask
    stages = [(v, K1), (vh, K1), (y ^ (y>>b), K2), (yh ^ (yh>>b), K2)]
    incoming = [np.zeros_like(u) for _ in range(5)]
    before = np.zeros(len(u), dtype=np.int64)
    peak_width = peak_degree = transitions = 0
    for i in range(n):
        next_c = [(((u>>i)&1) + ((G>>i)&1) + incoming[0]) >> 1]
        for state, (word, multiplier) in zip(incoming[1:], stages):
            total = state.copy()
            for j in range(i+1):
                if multiplier>>j&1:
                    total += (word>>(i-j))&1
            next_c.append(total>>1)
        # Seven bits per carry suffice for n <= 64.
        code = reduce(lambda a,b:a|b, (v << (7*j) for j,v in enumerate(next_c)))
        _, idx = np.unique(code, return_inverse=True)
        edges = np.unique(before * len(u) + idx)
        peak_width = max(peak_width, int(idx.max())+1)
        peak_degree = max(peak_degree, int(np.bincount(edges//len(u)).max()))
        transitions += len(edges)
        incoming, before = next_c, idx
    return peak_width, peak_degree, transitions


def run(n, small=False, sat=None):
    rng = random.Random(n+944)
    a,b = (30*n+32)//64, (27*n+32)//64
    q = (n-a)//2
    p = n-q
    mask, low, short = (1<<n)-1, (1<<p)-1, (1<<q)-1
    seed = SEED & mask
    label = (seed ^ (seed>>a)) & low
    inputs = np.arange(1<<q, dtype=np.uint64)
    v = (inputs << p) | label
    u = v ^ (v>>a) ^ (v>>(2*a))
    assert np.array_equal(u ^ (u>>a), v)
    uh = (u + G) & mask
    vh = uh ^ (uh>>a)
    def mix(word):
        y = (word*K1) & mask
        return ((y ^ (y>>b))*K2) & mask
    x, h = mix(v), mix(vh)
    key = int((vh & short)[(seed ^ (seed >> a)) >> p])
    if small:
        keys, counts = np.unique(vh & short, return_counts=True)
        key = int(keys[np.argmin(counts)])
    valid = ((vh & short) == key)
    ml, mh = matrix(n,rng), matrix(n,rng)
    values = np.zeros_like(v)
    # NumPy parity by bytes works independently of the circuit.
    lookup = np.array([i.bit_count() & 1 for i in range(256)], dtype=np.uint8)
    for i, (l,r) in enumerate(zip(ml,mh)):
        word = (x & l) ^ (h & r)
        bits = np.bitwise_xor.reduce(lookup[word.view(np.uint8).reshape(-1,8)], axis=1)
        values |= bits.astype(np.uint64) << i
    probes = rng.sample(range(1<<q), min(64, 1<<q))
    c = Circuit(q)
    def bits(k, length):
        return [k>>j & 1 for j in range(length)]
    raw = bits(label,p) + list(range(2,q+2))
    source = c.shiftxor(c.shiftxor(raw,a),2*a)
    # The inverse uses shifts a, 2a (their product gives the zero 3a shift).
    right = c.shiftxor(c.add(source,bits(G,n)),a)
    def branch(raw):
        return c.mul(c.shiftxor(c.mul(raw,K1),b),K2)
    leftout, rightout = branch(raw), branch(right)
    def parity(l,r):
        terms = [wire for word,mask in ((leftout,l),(rightout,r))
                 for j,wire in enumerate(word) if mask>>j & 1]
        return reduce(lambda a,b:c.gate('^',a,b), terms, 0)
    syndrome = [parity(l,r) for l,r in zip(ml,mh)]
    match = reduce(lambda a,b:c.gate('&',a,b), (c.gate('^', right[j], 1^(key>>j&1)) for j in range(q)), 1)
    cx,ca,pw,check = c.stats(syndrome + [match], probes)
    for j,z in enumerate(probes):
        assert sum((word>>j&1)<<i for i,word in enumerate(check[:-1])) == int(values[z])
        assert check[-1]>>j&1 == valid[z]
    target = int(values[np.flatnonzero(valid)[0]])
    if sat:
        return sat(n, key, c, syndrome, match, values, valid, target)
    low_tree = physical_tree(values, valid, n, target)
    high_tree = physical_tree(values, valid, n, target, True)
    degree = restricted_degree(values,valid,n,max(low_tree[2], high_tree[2]))
    return (n,q,key,int(valid.sum()),degree,*spectrum(values),*spectrum(np.where(valid, values, 0)),
            cx,ca,pw,*low_tree, *high_tree, *carry_paths(n,u[valid],v[valid],vh[valid],b))


if __name__ == '__main__':
    out = csv.writer(sys.stdout, lineterminator='\n')
    stats = 'cubes largest_cube max_cube_degree cube_terms trie_widths expected_visits_numerator planted_visits planted_hits'.split()
    out.writerow('n q key H restricted_degree degree union_monomials scalar_terms masked_degree masked_union masked_terms xor and peak_live'.split()
                 + [order+'_'+name for order in ('low','high') for name in stats]
                 + ['max_carry_tuples','max_next_tuples','carry_transitions'])
    ns = [int(z) for z in sys.argv[1:]] or [*range(12,25),64]
    for n in ns:
        out.writerow(run(n))
        if n == 64:
            out.writerow(run(n,True))
