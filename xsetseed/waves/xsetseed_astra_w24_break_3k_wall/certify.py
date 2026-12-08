"""Finite certificates for the support, polynomial, counting and list bounds."""
from collections import Counter
from fractions import Fraction as Q
from itertools import combinations, product
from functools import reduce
from random import Random

def mixed():
    checks=0
    for n in range(2,6):
        N=1<<n
        for x,u,v in product(range(N),repeat=3):
            diff=(x^u^v)-(x^u)-(x^v)+x
            common=u&v
            assert (diff%N==0)==(not common%(N//2))
            if common: assert (abs(diff)&-abs(diff))==2*(common&-common)
            checks+=1
    return checks

def triangle():
    rows=[]
    for u in range(1,5):
        K=1<<u
        S=set()
        for m,t,z in product(range(K),repeat=3):
            down=((z&m)+(t&~m),z&t)
            for left in range(K): S.add((z-left,*down))
        assert len(S)==3**(u-1)*(5*K-2)
        rows.append(len(S))
    return rows

def tetra():
    points=[(0,0,0),(0,0,1),(0,1,0),(1,0,0)]
    digits={tuple(a-b for a,b in zip(x,y)) for x in points for y in points}
    carries=list(product((0,-1),repeat=3))
    table=[[0]*8 for _ in carries]
    for j,c in enumerate(carries):
        for d in digits:
            v=[a+b for a,b in zip(c,d)]
            w=sum((x%2)<<i for i,x in enumerate(v))
            table[j][w] |= 1<<carries.index(tuple(x//2 for x in v))
    def step(state,w):
        v=0
        for i in range(8):
            if state>>i&1: v|=table[i][w]
        return v
    todo=[1]; states={}
    while todo:
        q=todo.pop()
        if q not in states:
            states[q]=[step(q,w) for w in range(8)]
            todo.extend(states[q])
    protected=set(states)-{0,1}
    assert states[1][0]==1 and states[1][7]==0
    assert set(states[1][1:7])<=protected
    assert all(set(states[q])<=protected for q in protected)
    actual={}
    G={(0,0,0)}
    for u in range(1,6):
        K=1<<u
        G={tuple(x+K//2*y for x,y in zip(s,p)) for s in G for p in points}
        residue={tuple((x-y)%K for x,y in zip(s,t)) for s,t in product(G,repeat=2)}
        assert len(residue)==(6*8**u+1)//7
        actual[u]=len(residue)
    return len(protected),actual

def sparse(i,bits):
    return sum(((i>>j)&1)<<v for j,v in enumerate(bits))

def val(x,cap):
    return cap if not x else min(cap,(x&-x).bit_length()-1)

def closure(bits,m):
    nodes=[sparse(i,bits) for i in range(1<<len(bits))]
    # Newton's monic basis. Each denominator valuation is exact at its own node.
    w=[min(m,sum(val(nodes[j]-nodes[i],m) for i in range(j))) for j in range(len(nodes))]
    def member(x):
        v=0
        for j,t in enumerate(nodes):
            if v<w[j]: return False
            v=min(m,v+val(x-t,m))
            if v==m: return True
        return v==m
    return member

def ideal():
    m=3
    physical=set()
    for h in range(4):
        for bits in combinations(range(m),h):
            sparse_set={sparse(i,bits) for i in range(1<<h)}
            physical.add(tuple(sorted(sparse_set)))
            predicted={x for x in range(1<<m) if closure(bits,m)(x)}
            truth=set(range(1<<m))
            # (X)_4 vanishes on every integer mod 8, so degrees 0..3 suffice.
            for coeff in product(range(8),repeat=4):
                zeros={x for x in range(8) if sum(c*x**j for j,c in enumerate(coeff))%8==0}
                if sparse_set<=zeros: truth &= zeros
            assert truth==predicted
    windows=0
    for m in range(4,13):
        L=(m+1-1).bit_length()
        for bits in combinations(range(min(m,9)),L):
            E=bits[-1]+1
            test=closure(bits,m)
            for x in range(1<<m):
                if (x% (1<<E)) & ~sum(1<<v for v in bits)==0:
                    assert test(x)
                    windows+=1
    bits=tuple(range(0,24,3))
    test=closure(bits,64)
    ghost=1<<22
    assert test(ghost) and ghost not in {sparse(i,bits) for i in range(1<<len(bits))}
    return len(physical),windows,hex(ghost)

def phases():
    # Exhaust the relative quotient endpoints, with independent exterior phases and an odd denominator.
    checks=0
    for p in range(3,8):
        N=1<<p
        for u in range(2,p):
            K=1<<u
            ell=min(2,u-1)
            for J in range(1,N,2):
                for d in (1,3,5):
                    r=(J*d)%N
                    step=1<<(u-ell)
                    D=(-pow(r,-1,step))%step
                    for z0 in range(K):
                        C=(-r*z0)%K
                        flags=[]
                        for j in range(1<<ell):
                            delta=D+j*step
                            z=(z0+delta)%K
                            w=(C+r*z)%N
                            assert w%step==step-1
                            flags.append(int(z<z0))
                            assert (w-C-r*z0)%N==(r*(delta-flags[-1]*K))%N
                        assert flags==sorted(flags)
                        checks+=1
    return checks

def bad_windows():
    # For every small dyadic slope, compare the rational grid discrepancy inequality with exact counts.
    Qlen=256
    H=16
    checks=0
    for j in range(4,13):
        mod=1<<j
        for r in range(1,mod,2):
            choices=[(q,min(q*r%mod,(-q*r)%mod)) for q in range(1,H+1)]
            q,err=min(choices,key=lambda a:(a[1],a[0]))
            assert H*err<=mod
            if q<=2: continue
            # Worst half-circle among all lattice phases. Histogramming the orbit suffices.
            v=sorted((i*r)%mod for i in range(Qlen))
            window=v+[x+mod for x in v]
            hi=0; largest=0
            for lo in range(Qlen):
                while hi<len(window) and window[hi]-window[lo]<mod//2: hi+=1
                largest=max(largest,hi-lo)
            assert Q(largest,Qlen)-Q(1,2)<=Q(2,q)+Q(2,H)+Q(q,Qlen)
            checks+=1
    return checks

def geometry():
    checks=0
    for n in range(6,12):
        b=(27*n+32)//64
        for p in range(n+1):
            visible={i for i in range(n) if all(j<p for j in range(i,n,b))}
            actual=set(range(n))
            for i in range(p,n):
                actual-={j for j in range(i,-1,-b)}
            assert actual==visible
            for x in range(1<<min(n,7)):
                # Probe every unknown input coordinate on a nonzero base.
                inv=lambda w: reduce(int.__xor__,(w>>t for t in range(0,n,b)))
                mask=sum(1<<i for i in visible)
                assert all((inv(x)^inv(x^(1<<j)))&mask==0 for j in range(p,n))
                checks+=1
    return checks

def pivot_words():
    # Three packed limbs: top [0,b), its full copy and the clipped upper r0 sites.
    rng=Random(2402)
    count=0
    b,r0=5,2
    K=1<<b
    for J in range(1,K,2):
        for holes in (0b10101,0b10110,0b11001):
            nchoices=1<<holes.bit_count()
            pos=[i for i in range(b) if holes>>i&1]
            highmask=holes>>(b-r0)
            tags=holes.bit_count()+highmask.bit_count()
            for base in range(K):
                choices=[(base+J*sparse(z,pos))%K for z in range(nchoices)]
                assert len({q&holes for q in choices})==nchoices
                zero=next(q for q in choices if not q&holes)
                end=next(q for q in choices if (q&holes)==holes)
                allowed=[(m,t) for m in range(K) for t in range(1<<r0) if rng.randrange(3)!=0]
                def leg(q,m,t):
                    return (q-zero,(q^m)-(zero^m),((q>>(b-r0))^t)-((zero>>(b-r0))^t))
                right={leg(end,m,t) for m,t in allowed}
                total={tuple(x-y for x,y in zip(r,leg(q,1,1))) for q in choices for r in right}
                density=Q(len(allowed),K*(1<<r0))
                assert len(total)>=nchoices*(1<<tags)*density
                count+=1
    return count

def higher_bands():
    # Cumulative displacement with arbitrary reference digits, computed by literal carry extraction.
    rng=Random(240024)
    checks=0
    for bands in ([(0,4),(6,3)],[(0,4),(5,2),(8,3)],[(1,5),(7,2),(11,2)]):
        for ell in (2,3):
            s0,u0=bands[0]
            driver=s0+u0-ell
            H=1<<ell
            for i in range(bands[-1][0]+bands[-1][1]+ell,22):
                N=1<<(i+1)
                A=i+1-driver
                for _ in range(6):
                    den=[rng.randrange(1,16,2) for _ in bands]
                    roots=[rng.randrange(1<<u) for _,u in bands]
                    base=rng.randrange(N)
                    for s,u in bands: base |= ((1<<u)-1)<<s
                    r0=rng.randrange(1,1<<(A-ell),2)
                    def displacement(r,t):
                        raw=r*pow(den[0],-1,N)%N
                        change=((roots[0]+(t<<(u0-ell)))%(1<<u0))-roots[0]
                        total=(r*change)<<s0
                        for j,(s,u) in enumerate(bands[1:],1):
                            f=(1<<u)-1
                            old=(base>>s)&f
                            want=(old-((base+total)>>s))&f
                            coef=raw*den[j]
                            z=(pow(coef,-1,1<<u)*want)&f
                            z=((roots[j]+z)&f)-roots[j]
                            total+=(coef*z)<<s
                            assert ((base+total)>>s)&f==old
                        return total%N
                    for t in range(H):
                        dz=displacement(r0,t)
                        for h in range(H):
                            r=r0+(h<<(A-ell))
                            assert (displacement(r,t)-dz)%N==((h*t)<<(i+1-ell))%N
                            checks+=1
    return checks

def raw_joint():
    rng=Random(2407)
    tests=0
    for n in (64,128,256,512,1024):
        N=1<<n; a=(30*n+32)//64; D=min(42,n-2*a,a//3)
        guard=((1<<(2*D))-1)<<(a-D) | ((1<<(2*D))-1)<<(2*a-D)
        g=(rng.getrandbits(n)&~guard&~((1<<D)-1)) | sum(1<<i for i in range(0,D,2))
        for swap in (0,1):
            u=rng.getrandbits(n)&~(1<<(a-1))&~(1<<(2*a-1))
            testsites=list(range(2,D,4))
            for j,i in enumerate(testsites):
                for k in (i,i+a,i+2*a,i-1,i-2): u&=~(1<<k)
                if (j+swap)%2: u |= 3<<(i-2)
            def point(x):
                z=(x+g)%N
                return (x,z,x^(x>>a),z^(z>>a))
            base=point(u)
            for select in range(1<<len(testsites)):
                delta=[0]*4
                for j,i in enumerate(testsites):
                    if (select>>j)&1:
                        for k,elem in enumerate((1<<a,1<<a,(1<<a)+1,(1<<a)+(1 if (j+swap)%2 else -1))):
                            delta[k]+=elem<<i
                assert point(u+delta[0])==tuple(x+y for x,y in zip(base,delta))
                tests+=1
    return tests

def quadratic():
    rng=Random(2462)
    checks=0
    for n in [*range(12,25),64]:
        N=1<<n; a=(30*n+32)//64; b=(27*n+32)//64
        k1,k2,g=[rng.randrange(1,N,2) for _ in range(3)]
        mask=N-1
        def polynomial(x,s):
            bits=[(x>>i)&1 for i in range(n)]+[0]*s
            return sum((bits[j]+bits[j+s]-2*bits[j]*bits[j+s])<<j for j in range(n))
        for _ in range(256):
            u=rng.randrange(N); u2=(u+g)%N
            xs=[]
            for raw in (u,u2):
                y=(k1*(raw^(raw>>a)))%N
                x=(k2*(y^(y>>b)))%N
                assert (y-k1*polynomial(raw,a))%N==(x-k2*polynomial(y,b))%N==0
                xs.append(x)
            m1,m2=rng.randrange(N),rng.randrange(N)
            actual=((m1&xs[0]).bit_count()+(m2&xs[1]).bit_count())%2
            for target in (0,1):
                total=sum(((m1>>i)&1)*((xs[0]>>i)&1)+((m2>>i)&1)*((xs[1]>>i)&1) for i in range(n))
                assert (((total-target)<<(n-1))&mask==0)==(actual==target)
            checks+=1
    return checks

def costs():
    H=Q(34)
    for s in (Q(0),Q(5),Q(10),Q(17),Q(34)):
        p=(226-s)/4 if s<=10 else (172-s)/3
        r=3*p-128 if p>=54 else 2*p-74
        assert p+s==64-r+H
        print(f"head {s}, prefix {p}, time {p+s}")
    # B - x >= 2.5 + 3 eta + 2L - D follows identically for k+u at the list threshold.
    for eta,u,h,x,L,D in product((Q(1,100),Q(1,4)),(Q(1),Q(3)),(0,Q(1)),(0,Q(1,2)),(0,Q(1,5)),(0,Q(1,10))):
        k=Q(15,2)+eta+L-u
        gap=10-k-u+h
        B=3*(k+u)-h+gap+x-D-Q(45,2)+eta
        assert B-x==Q(5,2)+3*eta+2*L-D

if __name__=='__main__':
    print('mixed word rectangles',mixed())
    print('visible digit checks',geometry())
    print('one-sided translated support',triangle())
    print('balanced translated automaton',tetra())
    print('Newton closures (word-modulus 64 exponent in native example)',ideal())
    print('quotient phase checks',phases())
    print('dyadic slope checks',bad_windows())
    print('coupled mask checks',pivot_words())
    print('compensated multiplier windows',higher_bands())
    print('joint first-round cube tuples',raw_joint())
    print('auxiliary bit systems',quadratic())
    costs()
