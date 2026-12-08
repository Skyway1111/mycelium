"""Variable-width affine carry hulls and exact finite planning."""
from functools import cache
from itertools import product
from pathlib import Path
import sys

WAVES = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WAVES / 'xsetseed_astra_w18_coupled_elim'))
from adaptive import Elim, band, dimension, inverse_mixer, lin, mix, shifts
from four import four_join


def hull_plan(D, active, width, rank, labels, max_bits=2, policy='optimal'):
    assert max_bits>=1 and labels>=1
    unit = 1 << rank
    exterior = (labels-1).bit_length()

    @cache
    def choose(at, carry, total):
        rem = active-at
        excess = width+active-rank-2*at+total
        def stop(raw):
            split = max(0, (raw-exterior)//2)
            return (labels*(1 << split)+(1 << (raw-split)))*unit + (labels << (rank+excess-raw))
        raw = min(range(rem+1), key=stop)
        best = (stop(raw), 0, raw)
        if policy == 'boundary':
            t = excess-rem
            step = 1 if D >> at & 1 == carry else 2
            if max_bits==1 or rem < step or rem-exterior <= 0 or t <= exterior-rem or 2*t >= rem-exterior:
                return best
            steps = (step,)
        elif policy == 'optimal':
            steps = range(1, min(rem,max_bits)+1)
        else:
            raise ValueError(policy)
        for bits in steps:
            size = 1 << bits
            d = ((D >> at) & (size-1))+carry
            cost = unit+sum(choose(at+bits,o,total+dimension(x))[0]
                            for o,x in enumerate((size-d,d)) if x)
            if cost < best[0] or policy == 'boundary':
                best = cost,bits,0
        return best
    return choose


def valuation(x):
    return (x & -x).bit_length()-1


@cache
def digit_hull(bits, digit, incoming, outgoing):
    size = 1 << bits
    t = digit+incoming if outgoing else size-digit-incoming
    if not t:
        return None
    s = valuation(t)
    odd = t >> s
    changes = [1 << k for k in range(s)]
    for k in range(1,odd.bit_length()):
        step = 1 << (s+k)
        changes.extend((step,t-step))
    dirs = []
    for i in changes:
        x = (2 << valuation(i))-1
        y = (2 << valuation(t-i))-1
        if outgoing:
            x,y = y,x
        dirs.append(x|(y << bits))
    origin = (size-t) if outgoing else (size-t) << bits
    return origin,tuple(dirs)


def translation(n,left,right,target,D,start,width,labels,rank,counts,max_bits=2,
                policy='optimal',four=False):
    """Stream all left words in the supplied strip satisfying the target and translation."""
    mod = 1 << n
    mask = mod-1
    D &= mask
    end = start+width
    assert 0 <= start <= end <= n and D % (1 << start) == 0
    labels = sorted(set(labels))
    if not labels:
        return
    first = min(end,valuation(D)) if D else end
    active = end-first
    choose = hull_plan(D >> first,active,width,rank,len(labels),max_bits,policy)
    f = (len(labels)-1).bit_length()
    def obs(word):
        return lin(left,word & mask)^lin(right,word >> n)
    def carry(x,at):
        low = (1 << at)-1
        return ((x & low)+(D & low)) >> at
    def parts(lo,hi,ci,co):
        Q = 1 << (hi-lo)
        k = ((D >> lo) & (Q-1))+ci
        for x in range(max(0,co*Q-k),min(Q,(co+1)*Q-k)):
            yield (x|(((x+k) % Q) << n)) << lo
    def visit(used,ci,origin,dirs,bounds):
        at = first+used
        _,bits,raw = choose(used,ci,len(dirs))
        if bits:
            Q = 1 << bits
            for co in range(2):
                sub = digit_hull(bits,(D >> at) % Q,ci,co)
                if sub is None:
                    continue
                def embed(x):
                    return ((x % Q)|((x >> bits) << n)) << at
                yield from visit(used+bits,co,origin^embed(sub[0]),
                                 dirs+tuple(map(embed,sub[1])),bounds+((at+bits,co),))
            return
        counts[0] += 1
        tail = at+raw
        common = dirs+tuple((1|mod) << i for i in (*range(start,first),*range(tail,end)))
        cols = common+tuple(mod << i for i in range(tail+1,end))
        elim = Elim([obs(v) for v in cols])
        if four:
            assert len(labels)==1
            cuts = [at+raw*j//4 for j in range(5)]
        else:
            cuts = [at,at+max(0,(raw-f)//2),tail]
        def records():
            for cs in product((0,1),repeat=len(cuts)-1):
                prev = (ci,)+cs[:-1]
                groups = []
                for lo,hi,c0,c1 in zip(cuts,cuts[1:],prev,cs):
                    group = []
                    for word in parts(lo,hi,c0,c1):
                        key,code = elim.reduce(obs(word))
                        group.append((key,0,word,code))
                    groups.append(group)
                if not all(groups):
                    continue
                ct = cs[-1]
                exits = (0,) if end==n else (ct,) if tail==end else (0,1)
                for ce in exits:
                    fixed = origin^((D & band(tail,end)) << n)
                    if tail<end:
                        fixed ^= ct << (n+tail)
                    def exteriors():
                        for low,high in labels:
                            a = low|(high << end)
                            b = low|(((high+(D >> end)+ce) << end) & mask)
                            yield fixed^a^(b << n)
                    if four:
                        value = next(exteriors())
                        target_key,target_code = elim.reduce(target^obs(value))
                        for word,code in four_join(groups,target_key,0,1,counts):
                            yield value^word,target_code^code,cs,ce
                    else:
                        index = {}
                        for value in exteriors():
                            target_key,target_code = elim.reduce(target^obs(value))
                            for key,_,word,code in groups[0]:
                                index.setdefault(target_key^key,[]).append((value^word,target_code^code))
                                counts[1] += 1
                        for key,_,word,code in groups[1]:
                            counts[1] += 1
                            for val,other in index.get(key,()):
                                yield word^val,code^other,cs,ce
        for fixed,code,cs,ce in records():
            for lift in elim.lifts(code):
                pair = fixed^lin(cols,lift)
                x,y = pair & mask,pair >> n
                counts[2] += 1
                if (x+D) & mask != y or (end<n and carry(x,end)!=ce):
                    continue
                if all(carry(x,j)==c for j,c in bounds+tuple(zip(cuts[1:],cs))):
                    yield x
    yield from visit(0,0,0,(),())
