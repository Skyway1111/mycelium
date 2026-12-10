"""Distinct integer witnesses. All matrices, transitions and censuses are integral."""
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
from math import comb
from random import Random


def count_pair(k, left, right):
    answer = 1
    for value in (0, 1):
        size = runs = 1
        for j in reversed(range(k)):
            copies = int((left>>j)&1 == value) + int((right>>j)&1 == value)
            if copies == 0:
                size, runs = size, size
            else:
                size = 2*size + (copies-1)*runs
        answer *= size
    return answer


def directional_count(k,left,right):
    total = 1
    for bit in (0,1):
        length = extra = 0
        for i in range(k+1):
            d = int((left>>i)&1 == bit)+int((right>>i)&1 == bit) if i<k else 0
            if d:
                extra += (d-1)<<length
                length += 1
            else:
                total *= (1<<length)+extra
                extra = length = 0
    return total


def witnesses(k, masks_left, masks_right):
    words = range(1<<k)
    if len(masks_left)==len(masks_right)==1:
        a,b=masks_left[0],masks_right[0]
        return {(v-u,(v^b)-(u^a)) for u in words for v in words}
    def side(masks):
        return [(u,*(u^m for m in masks)) for u in words]
    left,right=side(masks_left),side(masks_right)
    return {tuple(h-l for h,l in zip(v,u)) for u in left for v in right}


def columns(dimension):
    bits = list(product(range(2),repeat=dimension))
    index = {b:i for i,b in enumerate(bits)}
    tables = {}
    for l,r in product((b for b in bits if b[0]),repeat=2):
        allowed = {bits[0], l, r, tuple(x+y for x,y in zip(l,r))}
        rows = []
        for carry in bits:
            row = [0]*len(bits)
            for col in allowed:
                value = tuple(a+b for a,b in zip(carry,col))
                digit = index[tuple(x%2 for x in value)]
                row[digit] |= 1<<index[tuple(x//2 for x in value)]
            rows.append(row)
        tables[l,r] = rows
    return tables


def successor(state, table):
    result = [0]*len(table)
    while state:
        bit = state & -state
        result = [a|b for a,b in zip(result,table[bit.bit_length()-1])]
        state -= bit
    return [v for v in result if v]


def carry_counts(k,masks_l,masks_r,tables):
    dist = Counter({1:1})
    for i in range(k):
        l,r = (tuple([1,*[(m>>i)&1 for m in masks]]) for masks in (masks_l,masks_r))
        next_dist = Counter()
        for s,num in dist.items():
            for z in successor(s,tables[l,r]):
                next_dist[z] += num
        dist = next_dist
    return sum(v*s.bit_count() for s,v in dist.items())


def lump(tables):
    states = [1]
    seen = {1}
    by_size = {}
    for s in states:
        row = Counter()
        for table in tables.values():
            for z in successor(s,table):
                if z not in seen:
                    states.append(z)
                    seen.add(z)
                row[z.bit_count()] += 1
        assert s.bit_count() not in by_size or by_size[s.bit_count()]==row
        by_size[s.bit_count()] = row
    sizes = sorted(by_size)
    return len(states),tuple(tuple(by_size[i][j] for j in sizes) for i in sizes)


def type_coefficients(k):
    # Each monomial marks a uniformly oriented agreement. Mismatch signs are immaterial.
    coeff = [(1,1)]
    for _ in range(k):
        nxt = [[0,0] for _ in range(len(coeff)+1)]
        for j,(a,b) in enumerate(coeff):
            nxt[j][0] += 4*a
            nxt[j][1] += 2*b
            nxt[j+1][0] += 2*a+b
            nxt[j+1][1] += a+b
        coeff = nxt
    return [Fraction(a,comb(k,j)) for j,(a,b) in enumerate(coeff)]


def pair_audit(max_k=6):
    tables = columns(2)
    A,B = 1,1
    print("k  mask_pairs  distinct_pairs_summed")
    for k in range(1,max_k+1):
        actual = defaultdict(list)
        for l,r in product(range(1<<k),repeat=2):
            edges = witnesses(k,[l],[r])
            size = count_pair(k,l,r)
            assert size==len(edges)==directional_count(k,l,r)
            if k<=4:
                assert size==carry_counts(k,[l],[r],tables)
            eq = k-(l^r).bit_count()
            assert 1<<(2*k-eq) <= size <= 3**eq * 4**(k-eq)
            actual[eq].append(size)
        assert type_coefficients(k)==[Fraction(sum(actual[j]),len(actual[j])) for j in range(k+1)]
        A,B = 12*A+2*B, 2*A+6*B
        assert A==sum(map(sum,actual.values()))
        print(k,4**k,A)
    assert lump(tables)==(4,((10,2),(6,8)))


def triple_audit():
    tables = columns(3)
    assert lump(tables)==(9,((52,4),(66,20)))
    A,B = 1,2
    for k in (1,2,3):
        total=0
        for l0,l1,r0,r1 in product(range(1<<k),repeat=4):
            size=carry_counts(k,(l0,l1),(r0,r1),tables)
            assert size==len(witnesses(k,(l0,l1),(r0,r1)))
            total += size
        A,B = 52*A+4*B,66*A+20*B
        assert A==total
        print("triple",k,16**k,total)


def restored_audit():
    # D-D in the two independently signed coordinate sums has columns 0..2d.
    carries=list(product(range(4),repeat=2))
    tables=[]
    for copies in range(3):
        table=[]
        for a,b in carries:
            row=[0]*4
            for x,y in product(range(2*copies+1),range(5-2*copies)):
                out=(a+x)%2+2*((b+y)%2)
                row[out] |= 1<<carries.index(((a+x)//2,(b+y)//2))
            table.append(row)
        tables.append(table)
    states=[1]
    transitions={}
    for s in states:
        row=Counter()
        for t,weight in zip(tables,(1,2,1)):
            for z in successor(s,t):
                row[z]+=weight
                if z not in states:
                    states.append(z)
        transitions[s]=row
    groups={s:s.bit_count() for s in states}
    while True:
        labels=sorted(set(groups.values()))
        signatures={s:(groups[s],tuple(sum(n for z,n in transitions[s].items() if groups[z]==label)
                                      for label in labels)) for s in states}
        keys=list(dict.fromkeys(signatures.values()))
        if len(keys)==len(labels):
            by_label={label:row for label,row in keys}
            matrix=[by_label[label] for label in labels]
            break
        groups={s:keys.index(v) for s,v in signatures.items()}
    n=len(matrix)
    assert (len(states),n)==(10,6)
    eye=[[int(i==j) for j in range(n)] for i in range(n)]
    block=eye
    polynomial=[1]
    for k in range(1,n+1):
        block=[[sum(x*y for x,y in zip(row,col)) for col in zip(*block)] for row in matrix]
        trace=sum(block[i][i] for i in range(n))
        assert trace%k==0
        polynomial.append(-trace//k)
        for i in range(n):
            block[i][i]+=polynomial[-1]
    assert polynomial==[1,-28,248,-872,1248,-576,0]
    v=[1]*n
    for _ in range(80):
        w=[sum(x*y for x,y in zip(row,v)) for row in matrix]
        lower=min(Fraction(y,4*x) for x,y in zip(v,w))
        upper=max(Fraction(y,4*x) for x,y in zip(v,w))
        v=w
    assert Fraction("3.73817830350")<lower<=upper<Fraction("3.73817830351")
    for k in (1,2,3):
        for l,r in product(range(1<<k),repeat=2):
            edges=witnesses(k,[l],[r])
            restored={(x-a,y-b) for x,y in edges for a,b in edges}
            dist=Counter({1:1})
            for i in range(k):
                d=((l>>i)&1)+((r>>i)&1)
                nxt=Counter()
                for carry,w in dist.items():
                    for z in successor(carry,tables[d]):
                        nxt[z]+=w
                dist=nxt
            assert sum(s.bit_count()*w for s,w in dist.items())==len(restored)
    print("restored D-D growth lies in (3.73817830350, 3.73817830351)")


def energy_audit():
    trials=0
    for k in (2,3):
        B=1<<(k+1)
        m=B*B
        pairs=list(product(range(1<<k),repeat=2))
        for l,r in pairs[::1 if k==2 else 9]:
            support={(x+B*y)%m for x,y in witnesses(k,[l],[r])}
            assert len(support)==count_pair(k,l,r)
            valuations=Counter(((x-y)&-(x-y)).bit_length()-1 for x in support for y in support if x!=y)
            for w in (2,3,7):
                theory=Fraction()
                for v,num in valuations.items():
                    step=1<<v
                    h=(w-1+step)//(2*step)
                    theory += Fraction(num*4*step*(h*w-step*h*h),m)
                hist=Counter()
                collisions=0
                for I in range(1,m,2):
                    counts=Counter((I*d+t)%m for d in support for t in range(w))
                    collisions += sum(x*(x-1) for x in counts.values())
                    hist[len(counts)]+=1
                assert Fraction(2*collisions,m)==theory<=Fraction(w*w*len(support)*(len(support)-1),m)
                L=w*len(support)
                for H in range(1,min(m,L-1)+1):
                    hits=sum(n for a,n in hist.items() if a<=H)
                    assert 2*hits*(L-H)*len(support) <= H*(len(support)-1)*L
                trials+=1
    print("exact odd-multiplier energy identities",trials)


def rectangle_audit():
    k=3
    N=1<<k
    width=2*N-1
    sets=[[sum(1<<((x+N-1)*width+y+N-1) for x,y in witnesses(k,[a],[b]))
           for b in range(N)] for a in range(N)]
    for A in range(1,1<<N):
        col=[]
        for b in range(N):
            bits=0
            for a in range(N):
                if A>>a&1:
                    bits |= sets[a][b]
            col.append(bits)
        union=[0]*(1<<N)
        for B in range(1,1<<N):
            bit=B&-B
            union[B]=union[B-bit]|col[bit.bit_length()-1]
            assert union[B].bit_count()>=N*max(A.bit_count(),B.bit_count())
    print("literal union-of-witness rectangle bounds",(2**N-1)**2)


def translated_faces():
    k=3
    K=1<<k
    def face(axes):
        return {v for v in range(K*K) if v&~axes==0}
    def compress(points):
        points=set(points)
        for bit in [1<<i for offset in (0,k) for i in reversed(range(offset,offset+k))]:
            points={v&~bit if v&bit and v^bit not in points else v for v in points}
        return points
    trials=0
    for mask in range(K*K):
        base=face(mask)
        for dx,dy in product(range(K),repeat=2):
            shifted={((v+dx)%K)+K*((v//K+dy)%K) for v in base}
            assert compress(shifted)==base
            trials+=1
    rng=Random(220122)
    B=4*K
    for _ in range(180):
        a=rng.randrange(1,1<<K)
        b=rng.randrange(1,1<<K)
        union=set()
        normalized=set()
        for l,h in product(range(K),repeat=2):
            if not (a>>l&1 and b>>h&1):
                continue
            dx,dy=rng.randrange(K),rng.randrange(K)
            axes=(K-1)^(l&h) | ((l|h)<<k)
            normalized.update(((v+dx)%K)+K*((v//K+dy)%K) for v in face(axes))
            tau=rng.randrange(B*B)
            union.update((tau+x+B*y)%(B*B) for x,y in witnesses(k,[l],[h]))
        required=K*max(a.bit_count(),b.bit_count())
        assert len(normalized)>=required and 6*len(union)>=required
    print("translated bit faces",trials,"pair-dependent modular translation checks",180)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width",type=int,default=6)
    args=parser.parse_args()
    pair_audit(args.width)
    triple_audit()
    restored_audit()
    energy_audit()
    rectangle_audit()
    translated_faces()
