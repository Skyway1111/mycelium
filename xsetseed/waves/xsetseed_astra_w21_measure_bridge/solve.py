"""Compile and run the three observation charts on a supplied full-rank system."""
import functools
import json
import math
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def mask(bits):
    return (1 << bits) - 1


def band(start, width):
    return mask(width) << start


def center(value, modulus):
    return (value + modulus // 2) % modulus - modulus // 2


def runs(bits):
    while bits:
        start = (bits & -bits).bit_length() - 1
        rest = bits >> start
        width = (rest ^ (rest + 1)).bit_length() - 1
        yield start, width
        bits ^= band(start, width)


def closure(bits, shift):
    result = 0
    while bits:
        result |= bits
        bits >>= shift
    return result


def product_intervals(start, step, cap, quotient, low, high):
    parts = []
    for j, coefficients in enumerate(((low,), (high, low), (high,))):
        pos = start + j * step
        if pos >= cap:
            continue
        lo = quotient * sum(min(v, 0) for v in coefficients)
        hi = quotient * sum(max(v, 0) for v in coefficients)
        if lo == hi:
            continue
        if parts and pos < parts[-1][0] + parts[-1][1]:
            old, _, down, up = parts.pop()
            lo, hi = (lo << (pos-old)) - down, (hi << (pos-old)) + up
            pos = old
        width = min(cap-pos, max(1, (max(-lo, hi)-1).bit_length()))
        parts.append((pos, width, -lo, hi))
    return parts


def short_multiple(r, b):
    B = 1 << b
    bound = math.isqrt(B-1) + 1
    return next(p for p in range(1, bound + 1) if abs(center(p*r, B)) <= bound)


def fib_masks(width):
    values = [0]
    for i in range(width):
        values += [v | (1 << i) for v in values if i == 0 or not v & (1 << (i-1))]
    return [mask(width) ^ v for v in values]


def lane_masks(digit, width):
    states = [(0,0),(1,0)]
    for i in range(width):
        bit = (digit >> i) & 1
        following = []
        for carry, flips in states:
            change = bit ^ carry
            value = flips | (change << i)
            following.extend((out,value) for out in ((0,1) if change else (bit,)))
        states = following
    return {v for _,v in states}


def factors(spec, G, a, visible):
    result, occupied = [], 0
    for kind, pos, width, owner in spec:
        if width < 1 or pos < 0 or pos+width > visible or occupied & band(pos, width) or owner not in (0, 1):
            raise ValueError("stride factors must have disjoint visible support and an assigned side")
        occupied |= band(pos, width)
        m = mask(width)
        lanes = [(G >> shift) & m for shift in (pos, a+pos)]
        prefix = [mask(i) for i in range(width+1)]
        if kind == "zero" and pos == 0 and lanes == [0, 0]:
            diffs = prefix
        elif kind == "constant" and all(v in (0, m) for v in lanes):
            diffs = {x ^ y for x in prefix for y in prefix}
        elif kind == "fib" and any(v in (0, m) for v in lanes) and any(((v ^ (v >> 1)) & (m >> 1)) == m >> 1 for v in lanes):
            shifts = [0] if pos == 0 and lanes[0] == 0 else prefix
            diffs = {v ^ q for v in fib_masks(width) for q in shifts}
        elif kind == "lane" and any(v in (0,m) for v in lanes):
            constant = 0 if lanes[0] in (0,m) else 1
            shifts = [0] if pos == 0 and constant == 0 and lanes[0] == 0 else prefix
            diffs = {v ^ q for v in lane_masks(lanes[1-constant],width) for q in shifts}
        else:
            raise ValueError("the actual stride digits do not certify this factor")
        result.append((pos, width, owner, tuple(sorted(diffs))))
    return result


@functools.cache
def lattice(cap, noise, rays):
    data = [cap, len(rays), -1, noise, *(r for _, r in rays), *(c for c, _ in rays)]
    raw = subprocess.check_output([HERE/'.lattice'], input=' '.join(map(str, data))+'\n', text=True)
    values = list(map(int, raw.split()))
    return list(zip(values[::2], values[1::2]))


def compile_chart(spec):
    n, K1, K2, G = (spec[k] for k in ('n','K1','K2','G'))
    if not 12 <= n <= 64 or not K1 & K2 & 1:
        raise ValueError("expected 12..64 bits and odd units")
    N = 1 << n
    I, J, G = pow(K1,-1,N), pow(K2,-1,N), G % N
    a, b = (30*n+32)//64, (27*n+32)//64
    B = 1 << b
    kind = spec['kind']
    cap = n - spec.get('top', 0)
    if not 0 < cap <= n:
        raise ValueError("invalid precision")
    s = step = width = 0
    d = scale = 1
    high = n-b
    holes, erased = band(cap,n-cap), 0
    noise, rays, parts, covers = 2*mask(n-a), {}, [], []

    def ray(c, r):
        c = abs(center(c, 1 << cap))
        if c and r:
            rays[c] = rays.get(c, 0) + r

    if kind == 'first':
        k = n-cap
        s = cap-2*b
        if s < 0 or not 0 < k <= b:
            raise ValueError("the retained chart needs two full separated copies")
        erased = closure(holes,b) & mask(cap)
        if 'max_q' in spec:
            lim, err = spec['max_q'], spec['max_e']
            rel = next(((q,h) for q in range(1,lim+1,2) for h in range(-q,q+1)
                        if abs(center(I*(q-B*h),B*B)) <= err), None)
            if rel is None:
                raise ValueError("no retained relation in the requested box")
        else:
            rel = spec.get('relation')
        if rel is None:
            ray(I << s, mask(k))
            ray(I << (s+b), mask(k))
        else:
            q,h = rel
            if q <= 0:
                raise ValueError("positive divisor required")
            steps = mask(k)//q
            e = center(I*(q-B*h),B*B)
            ray(I << s, min(q-1,mask(k)))
            ray(I << (s+b), mask(k)+abs(h)*steps)
            noise += abs(e << s)*steps
        covers = factors(spec.get('factors', []),G,a,s)
    elif kind == 'bands':
        s, step, width, d, A, C = (spec[k] for k in ('start','step','width','d','A','C'))
        if not (high <= s < cap and 0 < width <= step and s+step+width <= cap
                and 0 < d < 1<<63 and d & 1):
            raise ValueError("invalid separated raw bands")
        numerator = A+(C << step)
        if (d*J-numerator) % (1 << (cap-s)):
            raise ValueError("incorrect two-digit residue")
        z = mask(width)//d
        holes |= band(s,width) | band(s+step,width)
        parts = product_intervals(s,step,cap,z,A,C)
        pre = band(cap,n-cap)
        for pos,w,_,_ in parts:
            pre |= band(pos,w)
        erased = closure(pre,b) & mask(high)
        for pos,w in runs(erased):
            ray(I << pos, mask(w))
        ray((I*numerator) << s,z)
        ray((I*numerator) << (s+step),z)
    elif kind == 'joint':
        s, step, width = n-2*b, b, spec['width']
        if cap != n or not 0 < width <= b:
            raise ValueError("joint chart needs full precision and two equal raw bands")
        r, upper = J % B, (J//B) % B
        if 'P' in spec:
            P = spec['P']
        else:
            bound = spec.get('max_P', math.isqrt(B-1)+1)
            emax = spec.get('max_e', bound)
            P = next((p for p in range(1,bound+1) if max(abs(center(p*t,B)) for t in (r,upper))<=emax
                      and abs(center(p*K1,N)) <= spec['max_d']), None)
            if P is None:
                raise ValueError("no dilation in the requested box")
        if not 0 < P < N:
            raise ValueError("invalid numerator")
        scale = center(P*K1,N)
        e, f = center(P*r,B), center(P*upper,B)
        U = mask(width)
        carry = (r*U+B-1)//B
        noise = abs(scale)*noise + P*mask(high) + (((abs(e)+abs(f))*U + P*carry) << high)
        holes = band(s,width) | band(s+b,width)
    else:
        raise ValueError("unknown chart")
    if spec.get('factors') and kind != 'first':
        raise ValueError("stride factors need visible first-shift bits")
    axes = lattice(cap,noise,tuple(sorted(rays.items())))
    # A saturated final group never needs a carry at its right endpoint.
    parts = [(pos,w,down if pos+w<cap else 0,up if pos+w<cap else 0) for pos,w,down,up in parts]
    header = [kind,cap,s,step,width,high,d,scale%N,holes,erased,len(parts)]
    return header, parts, covers, axes


def run(spec, rows=None, target='plant', salt=1, family='input', span=None):
    n = spec['n']
    if rows is not None and (len(rows)!=n or any(len(row)!=2 or any(x<0 or x>>n for x in row) for row in rows)):
        raise ValueError("one pair of n-bit masks per observation")
    header, parts, covers, axes = compile_chart(spec)
    lines = [[n,spec['K1']&mask(n),spec['K2']&mask(n),spec['G']&mask(n),n if span is None else span,
              salt,family,target], header,*parts,[len(covers)]]
    for pos,w,owner,diffs in covers:
        lines.append([pos,w,owner,len(diffs),*diffs])
    lines += [[len(axes)],*axes,*(rows or [])]
    return subprocess.check_output([HERE/'.reporter'], text=True,
                                  input=''.join(' '.join(map(str,row))+'\n' for row in lines))


if __name__ == '__main__':
    request=json.loads(Path(sys.argv[1]).read_text())
    t=request['target']
    if not isinstance(t,int) or not 0<=t<1<<request['chart']['n']:
        raise ValueError("an n-bit target integer is required")
    print(run(request['chart'],request['rows'],t),end='')
