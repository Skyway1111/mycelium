"""Eliminate a variable middle difference with a modular key and an observation quotient."""
from four import four_join
from adaptive import inverse_mixer, Elim, band, gray, lin, mix, shifts


def instance(n, d, k1, base, pins):
    a, b = shifts(n)
    s = n-a+d
    m = n-s
    bottom = n-2*a
    assert 0 < d <= a-bottom and s >= n-b and m >= 1
    free = band(bottom, bottom+d)
    upper = free << a
    B = ((1 << n)-1) ^ free ^ upper
    top = ((1 << m)-1-pow(k1, -1, 1 << m))//2
    z = (base & B & ((1 << s)-1)) | (top << s)
    return (B-2*z) % (1 << n), z | (pins & upper), free


def increment(width, delta):
    """(fixed low bits, left origin, right origin, outgoing signed carry)."""
    if delta == 0:
        yield 0, 0, 0, 0
        return
    assert delta in (-1, 1)
    for i in range(width+1):
        bits = min(width, i+1)
        x = (1 << i)-1 if delta == 1 else 1 << i if i < width else 0
        total = x+delta
        yield bits, x, total % (1 << bits), total // (1 << bits)


def middle_pieces(n, v, s, H, eps):
    both = 1 | (1 << n)
    for k, x, y, carry in increment(s-v, eps):
        shift = 1 + carry
        shared = int(shift == 2)
        for j, xx, yy, co in increment(H-s-shared, shift >> shared):
            base = ((x | (y << n)) << v) | ((xx | (yy << n)) << (s+shared))
            dirs = [both << i for i in range(v+k, s)]
            dirs += [both << i for i in range(s, s+shared)]
            dirs += [both << i for i in range(s+shared+j, H)]
            yield base, dirs, co


def product_join(n, left, right, target, origin, free, records, modulus, residue, counts, four=False):
    """F2 syndrome modulo free columns and one exact cyclic equation on selected variables."""
    mask = (1 << n)-1
    def observe(pair):
        return lin(left, pair & mask) ^ lin(right, pair >> n)
    elim = Elim([observe(v) for v in free])
    wanted = target ^ observe(origin)
    split = len(records)//2
    projected = [(v, weight, *elim.reduce(observe(v))) for v, weight in records]
    target_key, target_code = elim.reduce(wanted)
    def assignments(items):
        pair = key = code = value = selection = 0
        yield pair, key, code, value
        for serial in range(1, 1 << len(items)):
            toggle = serial & -serial
            v, weight, k, c = items[toggle.bit_length()-1]
            selection ^= toggle
            pair ^= v
            key ^= k
            code ^= c
            value = (value + (weight if selection & toggle else -weight)) % modulus
            yield pair, key, code, value
    if four:
        cuts=[len(records)*j//4 for j in range(5)]
        quarters=[[(k,value,w,c) for w,k,c,value in assignments(projected[a:b])]
                  for a,b in zip(cuts,cuts[1:])]
        kernel=[lin(free,k) for k in elim.kernel]
        for pair,code in four_join(quarters,target_key,residue,modulus,counts):
            initial=origin^pair^lin(free,target_code^code)
            for _,delta in gray(kernel):
                w=initial^delta
                counts[2]+=1
                yield w&mask,w >> n
        return
    index = {}
    for pair, key, code, value in assignments(projected[:split]):
        index.setdefault((target_key ^ key,(residue-value)%modulus), []).append((pair,target_code ^ code))
        counts[1] += 1
    kernel_pairs = [lin(free,k) for k in elim.kernel]
    for pair, key, code, value in assignments(projected[split:]):
        counts[1] += 1
        for match, lift in index.get((key,value), ()):
            initial = origin ^ pair ^ match ^ lin(free,code ^ lift)
            for _, delta in gray(kernel_pairs):
                w = initial ^ delta
                counts[2] += 1
                yield w & mask, w >> n


def raw_bits(z, A, r):
    return 2*z + min(z,A) + 2*min(r,max(0,z-A))


def chain(n, d, p, k1, k2, G, base, free, left, right, target, counts, z=None, four=False):
    a,b = shifts(n)
    s = n-a+d
    m = n-s
    q = s-b
    v = q+m
    H = p+q
    r,t,A = v-p,n-H,p-q
    assert 0 <= q <= p <= v <= s < H <= n and H-v >= 2
    assert k2 % (1 << p) == 1
    if z is None:
        z = min(range(t+1),key=lambda j:max(raw_bits(j,A,r),2*(r+t-j)))
    assert 0 <= z <= t
    N = 1 << n
    invert = inverse_mixer(n,k1,k2)
    U = (k2-1) >> p
    both = 1 | N
    modulus = 1 << z
    sel_mid = min(r,max(0,z-A))
    for length in range(1,m+1):
        low = min(A,length)
        mask_lo = band(q,q+low)
        # s >= p in this chart; the top middle-word increment has no low-p copy.
        fixed = mask_lo << n
        variable_low = min(z,low)
        records = [(both << (q+j), U << (j+1)) for j in range(variable_low)]
        for j in range(sel_mid):
            coeff = U << (A+j)
            records.extend(((1 << (p+j), coeff), (N << (p+j), -coeff)))
        for j in range(z):
            records.extend(((1 << (H+j), -(1 << j)), (N << (H+j), 1 << j)))
        common = [both << i for i in range(p) if not q <= i < q+variable_low]
        for j in range(sel_mid,r):
            common.extend((1 << (p+j),N << (p+j)))
        for j in range(H+z,n):
            common.extend((1 << j,N << j))
        for eps in (-1,0,1):
            constant = (1 << (s-q)) + (1 << low)-1 + (eps << (A+r))
            for origin, dirs, co in middle_pieces(n, v, s, H, eps):
                counts[0] += 1
                for xl,xh in product_join(n,left,right,target,fixed^origin,common+dirs,
                                          records,modulus,co+U*constant,counts,four):
                    u = invert(xl)
                    if u & ~free != base or mix(u+G,n,k1,k2) != xh:
                        continue
                    y = (k1*(u ^ (u >> a))) % N
                    yh = (y+(1 << s)) % N
                    if ((y^yh) >> s).bit_length() != length:
                        continue
                    if ((xh >> v)-(xl >> v)-(1 << (s-v))-eps) % (1 << (H-v)):
                        continue
                    yield u
