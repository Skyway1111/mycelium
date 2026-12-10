"""Carry-transcript Bellman reporter for a prescribed translation of an output strip."""
from functools import cache
from itertools import product
from four import four_join
from pathlib import Path
import sys

WAVES = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WAVES / 'xsetseed_astra_w16_carryhulls'))
from solvers import Elim, band, gray, invshift, lin, mix, pos, shifts, signed_mask, unmix


def inverse_mixer(n,k1,k2):
    modulus=1 << n
    mask=modulus-1
    a,b=shifts(n)
    i,j=pow(k1,-1,modulus),pow(k2,-1,modulus)
    def invert(x):
        y=invshift(j*x & mask,b,n)
        return invshift(i*y & mask,a,n)
    return invert


def dimension(length):
    if length == 0:
        return None
    return 2 * (length.bit_length() - 1) - ((length & -length).bit_length() - 1)


@cache
def piece(bits, digit, incoming, outgoing):
    radix = 1 << bits
    delta = digit + incoming
    begin = max(0, outgoing * radix - delta)
    end = min(radix, (outgoing + 1) * radix - delta)
    if begin >= end:
        return None
    def pair(x):
        return x | (((x + delta) % radix) << bits)
    origin = pair(begin)
    basis = Elim([pair(x) ^ origin for x in range(begin + 1, end)])
    dirs = tuple(v for v, _ in basis.pivots.values())
    assert len(dirs) == dimension(end - begin)
    return origin, dirs


def plan(bits, difference, active, width, rows, labels, policy='bellman'):
    """Exact integer cost scaled by 2**rows. policies include common k and boundary stopping."""
    assert bits >= 1 and labels >= 1 and rows >= 0
    radix = 1 << bits
    f = (labels - 1).bit_length()
    unit = 1 << rows

    @cache
    def choose(depth, incoming, rank):
        covered = depth * bits
        rem = active - covered
        excess = width + active - rows - 2 * covered + rank
        def charge(raw):
            a = max(0, (raw - f) // 2)
            return ((labels * (1 << a) + (1 << (raw - a))) * unit
                    + (labels << (rows + excess - raw)))
        length = min(range(rem + 1), key=charge)
        cost = charge(length)
        if rem < bits:
            return cost, length
        if isinstance(policy, int) and depth >= policy:
            return cost, length
        t = excess - rem
        if policy == 'boundary' and (rem <= f or t <= f - rem or 2*t >= rem - f):
            return cost, length
        digit = (difference >> covered) % radix
        d = digit + incoming
        children = [choose(depth + 1, o, rank + dimension(size))[0]
                    for o, size in enumerate((radix - d, d)) if size]
        expanded = unit + sum(children)
        if policy == 'bellman' and cost <= expanded:
            return cost, length
        return expanded, None
    return choose


def translation(n, left, right, target, difference, start, width, labels, rows,
                counts, bits=3, policy='bellman', four=False):
    """Yield every left word once. counts records leaves, list posts and affine lifts."""
    N = 1 << n
    mask = N - 1
    D = difference & mask
    end = start + width
    assert 0 <= start <= end <= n and D % (1 << start) == 0
    labels = sorted(set(labels))
    if not labels:
        return
    first = min(end, (D & -D).bit_length() - 1) if D else end
    active = end - first
    choose = plan(bits, D >> first, active, width, rows, len(labels), policy)
    f = (len(labels) - 1).bit_length()
    radix = 1 << bits
    both = 1 | N
    bounds = []

    def observe(pair):
        return lin(left, pair & mask) ^ lin(right, pair >> n)

    def digit_pairs(at, size, ci, co):
        base = 1 << size
        add = ((D >> at) % base) + ci
        for x in range(max(0, co*base-add), min(base, (co+1)*base-add)):
            yield (x | (((x+add) % base) << n)) << at

    def true_carry(x, bit):
        low = (1 << bit) - 1
        return ((x & low) + (D & low)) >> bit

    def visit(depth, incoming, origin, dirs):
        at = first + bits * depth
        _, length = choose(depth, incoming, len(dirs))
        if length is None:
            for outgoing in (0, 1):
                local = piece(bits, (D >> at) % radix, incoming, outgoing)
                if local is None:
                    continue
                v, basis = local
                def embed(p):
                    return ((p % radix) | ((p >> bits) << n)) << at
                bounds.append((at + bits, outgoing))
                yield from visit(depth + 1, outgoing, origin ^ embed(v),
                                 dirs + tuple(embed(x) for x in basis))
                bounds.pop()
            return
        counts[0] += 1
        middle = at + max(0, (length - f) // 2)
        tail = at + length
        cols = list(dirs) + [both << j for j in range(start, first)]
        cols += [both << j for j in range(tail, end)]
        cols += [N << j for j in range(tail + 1, end)]
        elim = Elim(list(map(observe, cols)))
        if four:
            assert len(labels)==1
            low,high=labels[0]
            cuts=[at+length*j//4 for j in range(5)]
            for carry in product((0,1),repeat=4):
                chain=(incoming,)+carry
                quarters=[]
                for j in range(4):
                    part=[]
                    for word in digit_pairs(cuts[j],cuts[j+1]-cuts[j],chain[j],chain[j+1]):
                        key,code=elim.reduce(observe(word))
                        part.append((key,0,word,code))
                    quarters.append(part)
                if not all(quarters):continue
                ct=carry[-1]
                for ce in ((0,) if end==n else (ct,) if tail==end else (0,1)):
                    fixed=origin^(low | (high << end))
                    fixed ^= (low | (((high+(D >> end)+ce) << end)&mask)) << n
                    fixed ^= (D & band(tail,end)) << n
                    if tail<end:fixed ^= ct << (n+tail)
                    key,code=elim.reduce(target ^ observe(fixed))
                    for word,rawcode in four_join(quarters,key,0,1,counts):
                        for sel in elim.lifts(code^rawcode):
                            pair=fixed ^ word ^ lin(cols,sel)
                            counts[2]+=1
                            x,y=pair&mask,pair >> n
                            if (x+D)&mask!=y:continue
                            if any(true_carry(x,j)!=c for j,c in bounds):continue
                            if any(true_carry(x,j)!=c for j,c in zip(cuts[1:],carry)):continue
                            if end==n or true_carry(x,end)==ce:yield x
            return
        for cm in (0, 1):
            for ct in (0, 1):
                carries = (0,) if end == n else (ct,) if tail == end else (0, 1)
                for ce in carries:
                    prefix = origin ^ ((D & band(tail, end)) << n)
                    if tail < end:
                        prefix ^= ct << (n + tail)
                    index = {}
                    for lo, high in labels:
                        ext = lo | (high << end)
                        hext = lo | (((high + (D >> end) + ce) << end) & mask)
                        for word in digit_pairs(at, middle-at, incoming, cm):
                            p = prefix ^ word ^ ext ^ (hext << n)
                            key, code = elim.reduce(target ^ observe(p))
                            index.setdefault(key, []).append((p, code))
                            counts[1] += 1
                    if not index:
                        continue
                    for word in digit_pairs(middle, tail-middle, cm, ct):
                        key, code = elim.reduce(observe(word))
                        counts[1] += 1
                        for p, code0 in index.get(key, ()):
                            for sel in elim.lifts(code ^ code0):
                                pair = p ^ word ^ lin(cols, sel)
                                counts[2] += 1
                                x, y = pair & mask, pair >> n
                                if (x + D) & mask != y:
                                    continue
                                if any(true_carry(x, j) != c for j,c in bounds):
                                    continue
                                if true_carry(x, middle) != cm or true_carry(x, tail) != ct:
                                    continue
                                if end == n or true_carry(x, end) == ce:
                                    yield x
    yield from visit(0, 0, 0, ())


def nominal(n, c, base, k1, k2, left, right, target, counts, sign=1):
    """Wave 17A original saddle enclosure, with an adaptive-depth reporter."""
    N = 1 << n
    L, high, free, extra = signed_mask(n, c, sign)
    G = ((N-1) ^ free) - 2*base
    correction = (k1-sign) % N
    e = n - ((correction & -correction).bit_length()-1) if correction else 0
    assert e <= n-shifts(n)[1]-high
    pins = (free & ((1 << e)-1)) | extra
    s = max(L, e)
    varying = band(0, c) | band(s, high)
    for _, phase in gray([1 << j for j in pos(pins)]):
        u0 = base | phase
        wl = mix(u0, n, k1, 1) & ~varying
        wh = mix(u0+G, n, k1, 1) & ~varying
        D = k2*(wh-wl) % N
        exteriors = [(k2*(wl+v) % (1 << s), 0) for v in range(1 << c)]
        for x in translation(n, left, right, target, D, s, n-s, exteriors, n, counts):
            u = unmix(x, n, k1, k2)
            if u & ~free == base and u & pins == phase and mix(u+G,n,k1,k2) == (x+D)%N:
                yield u
