import argparse
import json
import random
import time
from pathlib import Path


def reduce_word(x, pivots):
    for p in sorted(pivots, reverse=True):
        if x & (1 << p):
            x ^= pivots[p]
    return x


def basis(xs):
    pivots = {}
    for x in xs:
        while x:
            p = x.bit_length()-1
            if p not in pivots:
                pivots[p] = x
                break
            x ^= pivots[p]
    return pivots


def rank(xs):
    return len(basis(xs))


def matvec(cols, x):
    z = 0
    while x:
        bit = x & -x
        z ^= cols[bit.bit_length()-1]
        x ^= bit
    return z


def rotate(x, r, n):
    r %= n
    return ((x << r) | (x >> (n-r))) & ((1 << n)-1)


def state_step(x, y):
    z = x ^ y
    return rotate(x,49,64) ^ z ^ ((z << 21) & ((1 << 64)-1)), rotate(z,28,64)


def rows(cols, n):
    return [sum(((v >> i) & 1) << j for j,v in enumerate(cols)) for i in range(n)]


def min_beta(L, H, target):
    n = len(L)
    diff = basis(l^h for l,h in zip(L,H))
    cols = [reduce_word(l,diff) for l in L]
    t = reduce_word(target,diff)
    if t == 0:
        return 0
    d = len(diff)
    if n-d <= 18:
        seen, front = {0}, {0}
        for w in range(1,n+1):
            front = {u ^ c for u in front for c in cols} - seen
            if t in front:
                return w
            seen.update(front)
        raise ValueError("inconsistent syndrome")
    if d <= 18:
        piv, ker = {}, []
        for j,x in enumerate(cols):
            coeff = 1 << j
            while x and x.bit_length()-1 in piv:
                v,k = piv[x.bit_length()-1]
                x ^= v
                coeff ^= k
            if x:
                piv[x.bit_length()-1] = x,coeff
            else:
                ker.append(coeff)
        z = 0
        while t:
            v,k = piv[t.bit_length()-1]
            t ^= v
            z ^= k
        best = z.bit_count()
        for j in range(1,1 << len(ker)):
            z ^= ker[(j & -j).bit_length()-1]
            best = min(best,z.bit_count())
        return best
    return None


def forward_scan():
    n, mask = 64,(1 << 64)-1
    rng = random.Random(101042)
    states = [(1 << i,0) for i in range(n)] + [(0,1 << i) for i in range(n)]
    records = []
    for t in range(1,13):
        states = [state_step(x,y) for x,y in states]
        for name, cols in [('s0',[x for x,y in states]),('s1',[y for x,y in states]),
                           ('xor',[x^y for x,y in states])]:
            target = rng.getrandbits(64)
            for coord in ('state','folded'):
                L,H = cols[:n],cols[n:]
                if coord == 'folded':
                    L,H = [[c ^ (half[i-31] if i>=31 else 0) for i,c in enumerate(half)] for half in (L,H)]
                assert rank(L+H) == n
                def distance(cols):
                    return rank(l^h for l,h in zip(L,cols))
                post = [distance([rotate(h,r,n) for h in H]) for r in range(n)]
                pre = [distance([H[(j+r)%n] for j in range(n)]) for r in range(n)]
                left_out = [distance([(h << r) & mask for h in H]) for r in range(n)]
                right_out = [distance([h >> r for h in H]) for r in range(n)]
                left_in = [distance([H[j+r] if j+r<n else 0 for j in range(n)]) for r in range(n)]
                right_in = [distance([H[j-r] if j>=r else 0 for j in range(n)]) for r in range(n)]
                records.append(dict(t=t, observation=name, coordinates=coord, target=hex(target), L=rank(L), H=rank(H),
                                    same=post[0], post_rot=post, pre_rot=pre, post_left=left_out, post_right=right_out,
                                    pre_left=left_in, pre_right=right_in, min_beta=min_beta(L,H,target)))
    return records


def random_gl(n,rng):
    while True:
        B = [rng.getrandbits(n) for _ in range(n)]
        if rank(B)==n:
            return B


def tri_rank(B,w=0):
    # Only coordinates strictly more than w above the diagonal are prescribed.
    n = len(B)
    piv = {}
    increments = []
    for i,r in enumerate(B):
        x = r & (-1 << (i+w+1))
        while x:
            p = x.bit_length()-1
            if p not in piv:
                piv[p] = x
                increments.append(i)
                break
            x ^= piv[p]
            x &= -1 << (i+w+1)
    return len(increments)


def projected_cut(B,S):
    n = len(B)
    T = ((1 << n)-1)^S
    a = rank(B[i]&T for i in range(n) if S>>i&1)
    b = rank(B[i]&S for i in range(n) if T>>i&1)
    return dict(size=S.bit_count(),mask=hex(S),past_to_future=b,future_to_past=a,
                state_log2=a+b,live_prefix_log2=S.bit_count()+a,
                continuations_log2=n-S.bit_count()-a)


def profiles(B):
    n = len(B)
    lsb = list(range(n))
    both = sorted(lsb, key=lambda i:(min(i,n-1-i),i))
    result = {}
    for name,order in [('lsb',lsb),('ends',both)]:
        S = 0
        cuts = [projected_cut(B,S)]
        for i in order:
            S |= 1 << i
            cuts.append(projected_cut(B,S))
        result[name] = cuts
    mid = n//2
    result['all_mid_splits'] = [projected_cut(B,((1 << p)-1) | (((1 << (mid-p))-1) << (n-mid+p))) for p in range(mid+1)]
    return result


def band_upper(B,w,rng):
    n = len(B)
    best = n
    for trial in range(12):
        piv = {}
        ids = list(range(n))
        if trial:
            rng.shuffle(ids)
        for i in ids:
            free = sum(1<<j for j in range(max(0,i-w),min(n,i+w+1)))
            fixed = B[i] & ~free
            if reduce_word(fixed,basis(x & ~free for x in piv.values())):
                x = fixed | (rng.getrandbits(n)&free)
                while x and x.bit_length()-1 in piv:
                    x ^= piv[x.bit_length()-1]
                piv[x.bit_length()-1] = x
        for i in range(n):
            free = sum(1<<j for j in range(max(0,i-w),min(n,i+w+1)))
            assert reduce_word(B[i]&~free,basis(x & ~free for x in piv.values()))==0
        best = min(best,len(piv))
    return best


def corner(B,rng,diagonal):
    n = len(B)
    best = []
    for _ in range(250):
        rowset, colset = list(range(n)),(1<<n)-1
        pairs = []
        while rowset and colset:
            options = [i for i in rowset if B[i]&colset]
            if not options:
                break
            options.sort(key=lambda i:(B[i]&colset).bit_count()+rng.random()*3)
            i = options[0]
            bits = [j for j in range(n) if colset&B[i]&(1<<j)]
            j = (min(bits,key=lambda j:sum(r!=i and (B[r]>>j&1) for r in rowset)+rng.random()*3)
                 if diagonal else rng.choice(bits))
            pairs.append((i,j))
            colset &= ~B[i]
            rowset = [r for r in rowset if r!=i and (not diagonal or not (B[r]>>j&1))]
        if len(pairs)>len(best):
            best=pairs
    for i,(r,c) in enumerate(best):
        for j,(_,q) in enumerate(best):
            if i==j or i<j or diagonal:
                assert (B[r]>>q&1)==(i==j)
    return best


def dense_scan():
    rng = random.Random(4012905)
    records = []
    for n in (12,16,20,24,32,40,48,56,64):
        B = random_gl(n,rng)
        timer = time.perf_counter()
        p = profiles(B)
        elapsed = time.perf_counter()-timer
        rec = dict(n=n, rows=[hex(x) for x in B], profiles=p, seconds_all_profiles=elapsed)
        if n==64:
            rr = random.Random(19782)
            rec['rot_distances'] = [rank(x^(1<<((i-r)%n)) for i,x in enumerate(B)) for r in range(n)]
            rec['rot_hamming'] = [sum((x^(1<<((i-r)%n))).bit_count() for i,x in enumerate(B)) for r in range(n)]
            rec['logical_shifts'] = []
            rec['odd_linear_scalars'] = []
            for shift in range(1-n,n):
                delta=[x ^ (1<<(i-shift) if 0<=i-shift<n else 0) for i,x in enumerate(B)]
                rec['logical_shifts'].append(dict(shift=shift,rank=rank(delta),hamming=sum(x.bit_count() for x in delta)))
            for c in (1,1+(1<<(n-1))):
                Q=rows([(c<<j)&((1<<n)-1) for j in range(n)],n)
                delta=[v^q for v,q in zip(B,Q)]
                rec['odd_linear_scalars'].append(dict(c=hex(c),rank=rank(delta),hamming=sum(x.bit_count() for x in delta)))
            rec['triangular'] = dict(rank=tri_rank(B), hamming=sum((x>>(i+1)).bit_count() for i,x in enumerate(B)))
            rec['bands'] = {}
            for w in (0,1,2,4,8,16):
                rev = [int(f'{x:064b}'[::-1],2) for x in B[::-1]]
                rec['bands'][w] = dict(rank_lower=max(tri_rank(B,w),tri_rank(rev,w)),rank_upper=band_upper(B,w,rr),
                    hamming=sum((x&~sum(1<<j for j in range(max(0,i-w),min(n,i+w+1)))).bit_count() for i,x in enumerate(B)))
            rec['unit_lower_corner'] = corner(B,rr,False)
            rec['identity_corner'] = corner(B,rr,True)
        records.append(rec)
    return records


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('scan',choices=['dense','forward'])
    name = p.parse_args().scan
    out = (dense_scan if name=='dense' else forward_scan)()
    Path(name+'.json').write_text(json.dumps(out,indent=1)+'\n')
