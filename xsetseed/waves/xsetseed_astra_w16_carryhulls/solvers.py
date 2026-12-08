"""Exact output-difference, middle-window and joint-stride reporters."""
from collections import defaultdict


def band(lo, hi):
    return (1 << hi) - (1 << lo)


def pos(bits):
    while bits:
        bit = bits & -bits
        yield bit.bit_length() - 1
        bits ^= bit


def lin(cols, word):
    value = 0
    for j in pos(word):
        value ^= cols[j]
    return value


def gray(cols):
    value = 0
    yield 0, 0
    for j in range(1, 1 << len(cols)):
        value ^= cols[(j & -j).bit_length() - 1]
        yield j ^ (j >> 1), value


class Elim:
    """One quotient for every list record, with exact affine lifts."""
    def __init__(self, cols):
        self.pivots = {}
        self.kernel = []
        self.order = []
        for i, col in enumerate(cols):
            residue, lift = self.reduce(col)
            lift ^= 1 << i
            if residue:
                self.pivots[residue.bit_length() - 1] = residue, lift
                self.order = sorted(self.pivots, reverse=True)
            else:
                self.kernel.append(lift)

    def reduce(self, value):
        lift = 0
        # Highest-pivot-first elimination also gives canonical remainders off the image.
        for i in self.order:
            if value >> i & 1:
                col, code = self.pivots[i]
                value ^= col
                lift ^= code
        return value, lift

    def lifts(self, code):
        for _, k in gray(self.kernel):
            yield code ^ k


def shifts(n):
    return (30*n + 32)//64, (27*n + 32)//64


def mix(u, n, k1, k2):
    mask = (1 << n) - 1
    a, b = shifts(n)
    u &= mask
    y = k1*(u ^ (u >> a)) & mask
    return k2*(y ^ (y >> b)) & mask


def invshift(v, shift, n):
    while shift < n:
        v ^= v >> shift
        shift *= 2
    return v


def unmix(x, n, k1, k2):
    N = 1 << n
    a, b = shifts(n)
    y = invshift(pow(k2, -1, N)*x % N, b, n)
    return invshift(pow(k1, -1, N)*y % N, a, n)


def strip(n, left, right, target, D, start, width, lows, r, counts, cut=None):
    """lows supplies (low left residue, high aligned block label), at most O(1) per symbol.
    Bits below start and above start+width are fixed by a record. D is divisible by 2^start.
    The two active chunks share no variables with the affine suffix.
    """
    mask = (1 << n) - 1
    D &= mask
    assert D % (1 << start) == 0
    end = start + width
    j = min(width, (D & -D).bit_length()-1-start) if D else width
    first = start+j
    m = width-j
    lows = sorted(set(lows))
    if not lows:
        return
    c = (len(lows)-1).bit_length()
    excess = width+m-r
    l = min(m, max(0, round((2*excess+c)/3))) if cut is None else cut
    assert 0 <= l <= m
    l1 = min(l, max(0, (l-c)//2))
    l2 = l-l1
    # Boundary carry into the second list, into the suffix, and into the high exterior.
    mid, tail = first+l1, first+l
    rawpos = list(range(start, first)) + list(range(tail, end))
    cpos = list(range(tail+1, end))
    dirs = [left[i]^right[i] for i in rawpos] + [right[i] for i in cpos]
    elim = Elim(dirs)
    def contributions(lo, size, ci, co):
        maxword = 1 << size
        digit = (D >> lo) % maxword
        for x in range(maxword):
            total = x+digit+ci
            if total >> size == co:
                y = total % maxword
                yield x << lo, lin(left[lo:lo+size], x)^lin(right[lo:lo+size], y)

    for cm in range(2):
        for ct in range(2):
            for ce in range(2) if end<n and tail<end else (ct,) if end<n else (0,):
                # Interior carries above the suffix entry are independent.
                ysuf = D & band(tail, end)
                if tail<end:
                    ysuf ^= ct << tail
                const = lin(right, ysuf)
                index = defaultdict(list)
                for word, value in contributions(first, l1, 0, cm):
                    for low, high in lows:
                        xext = low | (high << end)
                        yext = low | (((high+(D >> end)+ce) << end) & mask)
                        key, lift = elim.reduce(target^const^value^lin(left,xext)^lin(right,yext))
                        index[key].append((xext | word, lift))
                        counts[0] += 1
                if not index:
                    continue
                for word, value in contributions(mid, l2, cm, ct):
                    key, lift = elim.reduce(value)
                    counts[0] += 1
                    for x0, code in index.get(key, ()):
                        for coeff in elim.lifts(lift^code):
                            counts[1] += 1
                            x = x0 | word
                            for k in pos(coeff & ((1 << len(rawpos))-1)):
                                x |= 1 << rawpos[k]
                            y = (x+D) & mask
                            # Check every guessed carry, including the unobserved top.
                            yrel = (x ^ D) & band(tail,end)
                            if tail<end:
                                yrel ^= ct << tail
                                yrel ^= (coeff >> len(rawpos)) << (tail+1)
                            if y & band(tail,end) != yrel:
                                continue
                            if end<n and ((x % (1 << end))+(D % (1 << end))) >> end != ce:
                                continue
                            assert lin(left,x)^lin(right,y)==target
                            yield x


def saddle(n, c):
    a, b = shifts(n)
    L = n-a-b
    return L, b+c, band(0,c) | band(L,b+c)


def signed_mask(n,c,sign):
    L,top,U=saddle(n,c)
    high=0
    if sign==-1 and c:
        a,b=shifts(n)
        high=1<<(2*b)
        delta=invshift(1|(1<<b)|high,a,n)
        assert U&delta==delta^high
        U^=delta
    return L,top,U,high


def cube(n, c, z, k1, k2, q, left, right, target, counts, sign=1):
    N = 1 << n
    L, top, U, high_pin = signed_mask(n,c,sign)
    B = N-1 ^ U
    assert z & ~B == 0 and (k2-q) % (1 << (n-L)) == 0
    G = (B-2*z) % N
    if sign==-1:
        assert (z^(z>>shifts(n)[0]))&1
    correction=(k1-sign)%N
    e=n-(correction&-correction).bit_length()+1 if correction else 0
    assert e <= n-shifts(n)[1]-top
    phasebits = (U & ((1 << e)-1)) | high_pin
    vbits = [1 << i for i in pos(phasebits)]
    s0 = max(L, e)
    free_w = band(0,c) | band(s0,top)
    w = min(n-s0, (q*((1 << (top-s0))-1)).bit_length())
    for _, phase in gray(vbits):
        s = z | phase
        wl, wh = (mix(s+g,n,k1,1) for g in (0,G))
        assert (wl^wh) % (1<<top) == 0
        bl, bh = wl & ~free_w, wh & ~free_w
        D = (k2*(bh-bl)) % N
        records = []
        for xi in range(1 << c):
            x0 = k2*(bl+xi) % N
            lo = x0 >> s0
            hi = lo+q*((1 << (top-s0))-1)
            blocks = {0} if w==n-s0 else {i % (1 << (n-s0-w)) for i in range(lo >> w,(hi >> w)+1)}
            records.extend((x0 % (1 << s0), block) for block in blocks)
        for x in strip(n,left,right,target,D,s0,w,records,n,counts):
            u = unmix(x,n,k1,k2)
            if u & ~U == z and u & phasebits == phase and mix(u+G,n,k1,k2)==(x+D)%N:
                yield u


def cut_windows(n, p, r):
    _, b = shifts(n)
    dirty = 0
    for i in range(p,n):
        dirty |= invshift(1 << i,b,n)
    known = ((1 << r)-1) & ~dirty
    runs = []
    while known:
        lo = (known & -known).bit_length()-1
        hi = lo
        while known >> hi & 1:
            hi += 1
        runs.append((lo,hi))
        known ^= band(lo,hi)
    return runs


def keys(y, delta, runs):
    out = [0]
    for lo,hi in runs:
        mask = (1 << (hi-lo))-1
        val = (y >> lo)+(delta >> lo)
        out = [base | (((val+c)&mask) << lo) for base in out for c in range(2 if lo else 1)]
    return set(out)


def packing(k1, r, s, L, ell=0):
    """Rounded progression in the product of the low and interior digit groups."""
    upper=(1 << (r-s))-1
    lower=(1 << ell)-1
    def tag(y):
        return (((y >> s)&upper) << ell) | (y&lower)
    def plus(x,y):
        return (((((x >> ell)+(y >> ell))&upper) << ell) | ((x+y)&lower))
    def exact(t):
        values=set()
        for j in range(-t*(1 << L),t*(1 << L)+1):
            value=k1*j
            whole,rem=divmod(value,1 << s)
            lo=value&lower
            for add in range(-2*t+int(rem!=0),2*t+1):
                values.add((((whole+add)&upper) << ell)|lo)
        return sorted(values)
    owner=[-1]*((upper+1)*(lower+1))
    two,five=exact(2),exact(5)
    centers=[]
    for x in range(len(owner)):
        if owner[x]<0:
            centers.append(x)
            for d in two:
                j=plus(x,d)
                if owner[j]<0:
                    owner[j]=x
    adjacent={}
    for c in centers:
        near=[plus(c,d) for d in five]
        adjacent[c]=[j for j in near if owner[j]==j]
    return owner,adjacent,tag


def middle(n,k1,k2,g,left,right,target,p,r,delta,counts,box=None,packed=None):
    """Optional box fixes exterior output bits, reducing only the audit domain."""
    N=1 << n
    a, b=shifts(n)
    inv1,inv2=pow(k1,-1,N),pow(k2,-1,N)
    low=(1 << p)-1
    if box is None:
        box=((0,N-1),(0,N-1))
    lo_col,hi_col=left,right
    (xl,ml),(xr,mr)=box
    assert not (xl&ml or xr&mr)
    highbits = [(0,i) for i in pos(ml&~low)]+[(1,i) for i in pos(mr&~low)]
    elim=Elim([(left,right)[a][i] for a,i in highbits])
    runs=cut_windows(n,p,r)
    known=sum(band(i,j) for i,j in runs)
    J=inv2 & low
    def records(base,free,columns):
        positions=list(pos(free&low))
        # XOR bases and their syndrome images travel in the same Gray order.
        directions=[((1 << i) << n)|columns[i] for i in positions]
        base_syn = lin(columns,base)
        for _, enc in gray(directions):
            word=base^(enc >> n)
            syn=base_syn^(enc%(1 << n))
            y=invshift(J*word & low,b,n)
            yield word,y,syn
    idx=defaultdict(list)
    for word,y,syn in records(xr,mr,hi_col):
        key,code=elim.reduce(syn)
        tag=(y&known) if packed is None else packed[0][packed[2](y)]
        idx[(key,tag)].append((word,code))
        counts[0]+=1
    for word,y,syn in records(xl,ml,lo_col):
        key,code=elim.reduce(target^syn)
        if packed is None:
            tags=keys(y,delta,runs)
        else:
            owner,adj,encode=packed
            tags=adj[owner[encode(y)]]
        counts[0]+=1
        for tag in tags:
            for second,lift in idx.get((key,tag),()):
                for sel in elim.lifts(code^lift):
                    x,h=word,second
                    for j in pos(sel):
                        side,i=highbits[j]
                        if side: h ^= 1 << i
                        else: x ^= 1 << i
                    counts[1]+=1
                    yl=invshift(inv2*x&(N-1),b,n)
                    u=invshift(inv1*yl&(N-1),a,n)
                    if mix(u+g,n,k1,k2)!=h:
                        continue
                    if packed is None and (invshift(inv2*h&(N-1),b,n)-yl-delta) % (1 << r):
                        continue
                    yield u


def exceptions(n,g,r,L):
    """Enumerate exceptional raw seeds from each bad low digit with unique ownership."""
    a,_=shifts(n)
    low=(1 << L)-1
    m=(1 << r)-1
    for lane in (0,a):
        digit=(g >> lane)&m
        # Upper carry may add one. Charge the enlarged exceptional set on both lanes.
        stop=min(1 << L,digit+int(lane!=0))
        for val in range((1 << L)-stop,1 << L):
            for rest in range(1 << (n-L)):
                u=(rest % (1 << lane)) | (val << lane) | ((rest >> lane) << (lane+L))
                if lane and bad_first(u,g,r,L):
                    continue
                yield u


def bad_first(u,g,r,L):
    return (u % (1 << L))+(g % (1 << r)) >= 1 << L


def bad(u,n,g,r,L):
    a,_=shifts(n)
    return bad_first(u,g,r,L) or ((u >> a) % (1 << L))+((g >> a) % (1 << r))+1 >= 1 << L


def stride(n,k1,k2,g,left,right,target,L,r,counts,box=None):
    a,b=shifts(n)
    s=n-2*b
    p=b+r
    assert 0<=s<r<=min(a,n-a) and 0<=L<=r and p<=n
    assert max(g%(1 << r),(g >> a)%(1 << r)) < 1 << L
    packed=packing(k1,r,s,L,min(s,max(0,p-2*b)))
    for u in middle(n,k1,k2,g,left,right,target,p,r,0,counts,box,packed):
        if not bad(u,n,g,r,L):
            yield u
    if box is None:
        rare=exceptions(n,g,r,L)
    else:
        # On a supplied audit box the cheaper complete left-word oracle handles the tail.
        (base,free),_=box
        rare=(unmix(base^dx,n,k1,k2) for _,dx in gray([1 << i for i in pos(free)]))
    for u in rare:
        if box is not None and not bad(u,n,g,r,L):
            continue
        x,h=mix(u,n,k1,k2),mix(u+g,n,k1,k2)
        if box is not None and h & ~box[1][1] != box[1][0]:
            continue
        counts[2]+=1
        if lin(left,x)^lin(right,h)==target:
            yield u
