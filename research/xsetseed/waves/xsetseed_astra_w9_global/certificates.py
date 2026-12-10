"""Independent finite checks for the aggregate, algebraic and representation bounds."""
import csv
import itertools
import random
import sys
from collections import Counter

from fiber import restricted_degree
import numpy as np


def balanced_volume(size, parts):
    low, rem = divmod(size,parts)
    return ((parts-rem) << (low-1)) + (rem << low)


def aggregate():
    totals = {}
    with open('../xsetseed_astra_w8_circuit/census.csv') as f:
        for row in csv.reader(f):
            n, name, h, d, _, _, _, freq = row
            n,h,d,freq = map(int,(n,h,d,freq))
            unit = 1<<n
            upper = min([unit+(1<<d)]+[r*unit+balanced_volume(h,r) for r in range(1,h+1)])
            # Every cover covers a simplex of d+1 vertices.
            lower = min(r*unit+balanced_volume(d+1,r) for r in range(1,d+2))
            # If r>d+1, at least r flats are visited, above the simplex cover.
            assert lower<=upper
            group = totals.setdefault((n,name), [0,0,0,0,0])
            for j, value in enumerate((1,h,lower,upper,int(lower==upper))):
                group[j]+=freq*value
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow('n family labels seeds lower_numerator upper_numerator exact_bins'.split())
    for (n,name),row in totals.items():
        assert row[1]==1<<n
        out.writerow([n,name,*row])


def rank(rows):
    basis={}
    for x in rows:
        while x:
            j=x.bit_length()-1
            if j not in basis:
                basis[j]=x
                break
            x ^= basis[j]
    return len(basis)


def path_hist(r,q):
    # The alternating stride starts with g_a=1, so the initial carry is active.
    states=Counter({(True,0):1})
    for _ in range(r):
        following=Counter()
        for (active, forced),v in states.items():
            if active:
                following[True,forced+1]+=v
                following[False,forced+1]+=v
            else:
                following[True,forced]+=v
        states=following
    counts=Counter()
    for (_,s),v in states.items():
        counts[1<<(q-s)]+=v
    return counts


def tests(n):
    a,b=(30*n+32)//64,(27*n+32)//64
    q=(n-a)//2; p=n-q; mask=(1<<n)-1; r=n-2*a
    rng=random.Random(1100+n)
    def zap(x):return x^(x>>a)
    def undo(x):return x^(x>>a)^(x>>(2*a))
    G=(1<<(n-1))+sum(1<<(a+j) for j in range(0,r,2))
    hist=path_hist(r,q)
    for l in {0,1, (1<<p)-1,rng.getrandbits(p)}:
        vals=Counter(zap((undo(l+(z<<p))+G)&mask)&((1<<q)-1) for z in range(1<<q))
        assert Counter(vals.values())==hist
    # The max-degree and threshold bits use full physical cubes.
    k1=1+(1<<(n-1)); g=1<<(n-1)
    d=q//2; gap=p-b; base=1<<d
    def left(z,k2):
        v=z<<p
        assert zap(undo(v))==v and zap((undo(v)+g)&mask)&((1<<q)-1)==0
        y=k1*v&mask
        return (y^(y>>b))*k2&mask
    # At small widths where the inverse stride changes a short key bit, it is
    # still constant in z. The chosen widths put those bits above the short key.
    for z in range(1<<q):
        assert left(z,mask)>>(gap+q)&1 == bool(z)
    rows=[]
    for i in range(base):
        row=0
        for j in range(base):
            bit=left(i+base*j,1+base)>>(gap+2*d)&1
            expected=(j&1)^int(i+j>=base)
            assert bit==expected
            row |= (bit^(j&1))<<j
        rows.append(row)
    assert rank(rows)==base-1
    # Triangular mixed derivatives restricted to the same middle-weight slice.
    if q>=10:
        rows=[]
        for j in range(2,q-2):
            active={j-2,j-1,q-2,q-1}
            free=[i for i in range(q) if i not in active and i not in (j-3,j-4)]
            common=sum(1<<i for i in free[:q//2-2])
            four=[common|(1<<i)|(1<<k) for i in (j-2,q-2) for k in (j-1,q-1)]
            assert all(z.bit_count()==q//2 for z in four)
            out=0
            for z in four:out ^= left(z,3+(1<<(n-1)))>>gap
            assert (out&-out)==1<<j
            rows.append(out&((1<<q)-1))
        assert rank(rows)==q-4
    # First copied digit plus bounded noise saturate the exact box.
    e=(a+1)//2
    step=(1<<(b-e))+1
    # The gap comparison is exact, without enumerating all cases at width 64.
    for k in range(e,n//2+1):
        mod=1<<(n-k)
        delta=step<<(n-k-b)
        W=2*((1<<(n-a))-1)
        assert (1<<e)*delta>=mod and delta<=2*W
        if n<=24:
            residues=sorted({j*delta%mod for j in range(1<<e)})
            assert max(v-u for u,v in zip(residues,residues[1:]+[residues[0]+mod]))<=2*W
    # Direct formula check on all bit-reversal bucket cuts and top widths.
    for l in range(n-b+1):
        for h in range(n-b+1):
            free=set(range(l,n-h))
            for k in range(n//2+1):
                assert len(free & set(range(n-k,n))) == max(0,n-h-max(l,n-k))
                assert len(free & set(range(k))) == max(0,min(k,n-h)-l)
    # For P odd, all projected multiplication pairs, even given v mod P.
    B=1<<(n//2)
    for P in (3,5,7,15,31):
        if 2*P-2>=B:continue
        pairs=set()
        # Use even word width for the CRT construction.
        for j in range(P):
            for i in range(P):
                v=i+B*j; quotient,y=divmod((B+1)*v,B*B)
                assert quotient==j
                pairs.add((v%P,y%P))
        assert len(pairs)==P*P
        if 2*P-1<B:
            pairs.clear()
            for j in range(P):
                for i in range(1,P+1):
                    v=i+B*j
                    quotient,y=divmod((B*B-B-1)*v,B*B)
                    assert quotient==v-j-1
                    pairs.add((v%P,y%P))
            assert len(pairs)==P*P


def interpolation_checks():
    rng = random.Random(127)
    for q in range(2,7):
        width = 1<<q
        for _ in range(60):
            values=np.array([rng.randrange(4) for _ in range(width)],dtype=np.uint64)
            valid=np.array([rng.randrange(3)!=0 for _ in range(width)])
            if not valid.any():continue
            z=np.flatnonzero(valid).tolist()
            def word(fn):return sum(int(fn(i))<<j for j,i in enumerate(z))
            outputs=[word(lambda i:int(values[i])>>k&1) for k in range(2)]
            for d in range(q+1):
                mono=[word(lambda i:(i&s)==s) for s in range(width) if s.bit_count()<=d]
                if rank(mono)==rank(mono+outputs):break
            assert restricted_degree(values,valid,2,0)==d


def slice_checks():
    # All list-label assignments may be arbitrary. Eliminate the columns of
    # the disjoint-representation incidence matrix modulo two.
    for n in range(5,10):
        for sizes in ((1,2),(2,2),(1,1,2)):
            w=sum(sizes)
            parts=[[sum(1<<i for i in sub) for sub in itertools.combinations(range(n),k)] for k in sizes]
            sums=[sum(1<<i for i in sub) for sub in itertools.combinations(range(n),w)]
            shifts=list(itertools.accumulate([0]+[len(x) for x in parts]))
            rows=[]
            for idx in itertools.product(*(range(len(x)) for x in parts)):
                union=0
                for i,j in enumerate(idx):union |= parts[i][j]
                if union.bit_count()!=w:continue
                bits=sum(1<<(shifts[i]+j) for i,j in enumerate(idx))
                rows.append(bits | (1<<(shifts[-1]+sums.index(union))))
            nlabels=shifts[-1]
            admitted=len(sums)+rank([r&((1<<nlabels)-1) for r in rows])-rank(rows)
            assert admitted==n


def signed_slice_checks():
    # Pair types on distinct coordinates: (+,0), (0,+), (+,-), (-,+).
    for n in range(6,10):
        for a,b in ((1,1),(1,2),(2,2)):
            if n-a-b-2<2:continue
            maps=[{}, {}, {}]
            def key(side, label):
                table=maps[side]
                if label not in table:table[label]=len(table)
                return table[label]
            tuples=[]
            for i,j in itertools.permutations(range(n),2):
                rest=set(range(n))-{i,j}
                for left in itertools.combinations(rest,a):
                    for right in itertools.combinations(rest-set(left),b):
                        l=sum(1<<x for x in left);r=sum(1<<x for x in right)
                        tuples.append((key(0,(l|(1<<i),j)),key(1,(r|(1<<j),i)),key(2,l|r)))
            m0,m1,mu=map(len,maps)
            vectors=[(1<<l)|(1<<(m0+r))|(1<<(m0+m1+u)) for l,r,u in tuples]
            listmask=(1<<(m0+m1))-1
            dim=mu+rank([x&listmask for x in vectors])-rank(vectors)
            assert dim==n


if __name__=='__main__':
    if sys.argv[1:]==['aggregate']:
        aggregate()
    else:
        interpolation_checks()
        slice_checks()
        signed_slice_checks()
        for n in [*range(12,25),64]:
            tests(n)
        print('Passed physical histograms, restricted interpolation, carry rank, fixed-weight representations, all chart cuts and odd-modulus projections.')
