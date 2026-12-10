#!/usr/bin/env python3
"""Independent arithmetic, reference CLI, dependency and projection checks."""
import argparse
from collections import Counter
from pathlib import Path
from math import gcd
from random import Random
from subprocess import check_output

SIZE = 1 << 64
M = SIZE - 1
G, S = 0x9E3779B97F4A7C15, 0x6A09E667F3BCC909
K1, K2 = 0xBF58476D1CE4E5B9, 0x94D049BB133111EB
rng = Random(0x20380E)
def mask(n):
    return (1 << n) - 1
def mix_stages(u):
    u &= M
    v = u ^ (u >> 30)
    y = v*K1 & M
    w = y ^ (y >> 27)
    x = w*K2 & M
    return v, y, w, x, x ^ (x >> 31)
def rot(a, r):
    return (a << r | a >> (64-r)) & M
def advance(l, h):
    t = l ^ h
    return (rot(l,49) ^ t ^ (t << 21)) & M, rot(t,28)
def forward(s, x, z):
    u = s ^ S
    l, h = mix_stages(u)[-1], mix_stages(u+G)[-1]
    r = []
    for k in range(4):
        r.append(((rot((l+h)&M,17)+l)&M) >> 32)
        l,h = advance(l,h)
    def word(a,b):
        return ((a << 32) + b - ((b >> 31) << 32) | 1) & M
    a,b = word(*r[:2]), word(*r[2:])
    return a,b,s ^ (16*(x*a+z*b) & M)
def v2(x):
    return (x & -x).bit_length()-1 if x else 64
def check_cli(exe):
    cases = [(1000,5,7),(M,-1875000,1875000),(0,0,0)]
    for i in range(200):
        s=rng.getrandbits(64)
        x,z=(rng.randint(-1875000,1875000) for _ in range(2))
        cases.append((s,x,z))
    for s,x,z in cases:
        out = check_output([exe,str(s),str(x),str(z)],text=True)
        vals = tuple(int(line.split(' = ')[1]) & M for line in out.splitlines())
        assert vals == forward(s,x,z)
    witness_rows = Path(__file__).with_name('collisions.tsv').read_text().splitlines()[1:]
    for row in witness_rows:
        x,z,s1,s2,d=map(int,row.split())
        q=5+min(v2(x),v2(z))
        assert (s1^s2)&mask(q)==0 and (s1^s2)>>q&1
        for s in (s1,s2):
            out=check_output([exe,str(s),str(x),str(z)],text=True)
            assert int(out.splitlines()[-1].split(' = ')[1])&M==d==forward(s,x,z)[2]
    print('full 64-bit collision pairs checked directly with reference executable',len(witness_rows))
    assert forward(1000,5,7)[2] == 5504131388542975368
    print('external forward CLI comparisons',len(cases))
def fibers():
    checks=0
    for n in range(6,11):
        # coefficient words modulo 2^n; divide out block factor 16.
        h0=n-4
        for x,z in [(1,0),(0,-1),(1,1),(5,7),(3,-3),(2,6),(-8,0),(0,0)]:
            v=min(v2(x),v2(z)); fixed=min(n,5+v)
            for bits in {h0,n}:
                m=mask(bits)
                counts=Counter((16*(x*a+z*b))&mask(n) for a in range(1,m+1,2)
                                                       for b in range(1,m+1,2))
                poss=[t for t in range(1<<n) if (t^((x+z)<<4))&mask(fixed)==0]
                assert set(counts)==set(poss)
                assert set(counts.values())=={(1<<(2*(bits-1)))//len(poss)}
                checks+=1
    print('exhaustive full vs reduced odd-pair fiber histograms',checks)
def wrap_lines(h,p,r,w):
    m=1<<h; n=m//2
    low=sum(c*(1 if c>=0 else m-1) for c in (p,r))
    high=sum(c*(m-1 if c>=0 else 1) for c in (p,r))
    ceil=lambda a,b:-((-a)//b)
    def bounds(a,b):
        if b<0: return bounds(n-1-a,-b)
        return ceil(-a,b),(n-1-a)//b
    out={}
    for k in range(ceil(low-w,m),(high-w)//m+1):
        target=w+k*m-p-r
        if target&1:continue
        target//=2;g=gcd(p,r)
        if target%g:continue
        if r==0:
            count=n if 0<=target//p<n else 0
        else:
            step=abs(r)//g
            a=target//g*pow(p//g,-1,step)%step
            b=(target-p*a)//r
            t0,t1=bounds(a,step)
            slope=-(p//g)*(1 if r>0 else -1)
            if slope:
                b0,b1=bounds(b,slope)
                t0,t1=max(t0,b0),min(t1,b1)
            elif not 0<=b<n:
                t1=t0-1
            count=max(0,t1-t0+1)
        if count: out[k]=count
    return out
def lattice():
    for h in range(2,9):
        for p,r in [(5,7),(3,-3),(0,1),(-5,0),(1,-1),(-4,-3)]:
            m=1<<h
            for w in range((p+r)&1,m,2):
                actual=Counter((p*a+r*b-w)//m for a in range(1,m,2) for b in range(1,m,2)
                               if (p*a+r*b)&(m-1)==w)
                assert actual==wrap_lines(h,p,r,w)
    s=1000;d=forward(s,5,7)[2]
    hist=wrap_lines(60,5,7,(d^s)>>4)
    assert sum(hist.values())==1<<59
    print('native (5,7), seed 1000 integer lines',len(hist),'min/max sizes',min(hist.values()),max(hist.values()),'sum',sum(hist.values()))
def partial_cones():
    # Holding a low prefix fixed; finite witnesses for every possible first stage change.
    for k in range(1,64):
        diffs=[0]*14
        for _ in range(512):
            u=rng.getrandbits(64)
            v=(u&mask(k)) | ((rng.getrandbits(64) & ~mask(k)))
            def features(u):
                a,b=mix_stages(u),mix_stages(u+G)
                l,h=advance(a[-1],b[-1])
                t,w=advance(*advance(l,h))
                return (*a,*b,l,h,t,w)
            for j,(a,b) in enumerate(zip(features(u),features(v))):
                diffs[j]|=a^b
        predicted=[max(0,k-30)]*2+[max(0,k-57)]*2+[0]
        assert [v2(x) for x in diffs] == predicted*2+[0]*4
        assert all(x==M for x in [diffs[4],diffs[9],*diffs[10:]])
        if k in [5,27,30,32,55,57,59,63]:
            print('fixed raw low',k,'sharp low invariants by mix stage',*predicted)
    print('final-state bit variation witnessed at all 63 proper low-prefix cuts')
    # One high prefix, many low values, stable first folded high on both branches.
    q=5; hi=rng.getrandbits(34)<<30
    maxlow=(1<<30)-(G&mask(30))
    lows=[(rng.randrange(maxlow>>q)<<q)|1 for _ in range(1024)]
    us=[hi|low for low in lows]
    assert len({(u+G)>>30 for u in us})==1
    def words(u):
        l=mix_stages(u)[-1];h=mix_stages(u+G)[-1]
        p=advance(l,h);r=advance(*advance(*p))
        return (l,h,*p,*r)
    base=words(us[0]);seen=[0]*len(base)
    for u in us:
        for i,w in enumerate(words(u)):
            seen[i]|=w^base[i]
    assert all(x==M for x in seen)
    print('one fixed high-34 tile varied every bit in all six final state words')
def guard_support():
    # Propagate the exact linear forms sourcing the three narrow windows before the two additions.
    def state(l,h,k):
        for _ in range(k): l,h=advance(l,h)
        return l,h
    def packed(l,h,k,p,g):
        l,h=state(l,h,k)
        w=p+g;m=mask(w)
        return ((l>>(15-g))&m)|(((h>>(15-g))&m)<<w)|(((l>>(32-g))&m)<<(2*w))
    for k in [1,3]:
        for p,g in [(2,2),(8,4),(12,4),(16,4)]:
            supp=[]
            for side in [0,1]:
                used=0
                for j in range(64):
                    # Columns are before the final x ^ (x >> 31) in each branch.
                    x=(1<<j) ^ ((1<<j)>>31)
                    if packed(x if side==0 else 0,x if side else 0,k,p,g):
                        used |= 1<<j
                supp.append((used.bit_count(),used.bit_length()-1))
            print('pre-final-xor K2 product taps, k,p,g=',k,p,g,'(count, highest)',*supp)
def triangle():
    # On y in {0,1} the comparator is precisely the AND of y and all 30 x bits.
    for x in [0,mask(30),*(mask(30)^(1<<k) for k in range(30))]:
        for y in (0,1):
            l=(x<<33)|(mask(17)<<16);h=y<<33
            assert ((((rot((l+h)&M,17)+l)>>33)&1)^1^(x&1))==int(y==1 and x==mask(30))
    for m in [4,8,10]:
        n=1<<m
        basis={}
        for x in range(n):
            row=0
            for j in range(n):
                y=(1<<30)-n+j
                l=(x<<33)|(mask(17)<<16);h=y<<33
                bit=((rot((l+h)&M,17)+l)>>33)&1
                assert bit==((x&1)^1^int(x+j>=n))
                row|=bit<<j
            while row:
                p=row.bit_length()-1
                if p not in basis:
                    basis[p]=row
                    break
                row^=basis[p]
        assert len(basis)==n
        print('native comparator restricted rank',n,len(basis))
def axis():
    for i in range(5000):
        s=rng.getrandbits(64)
        x=rng.choice([-1,1])*(1<<(i%21))
        a,b,d=forward(s,x,0)
        h=60-v2(x)
        known=(((d^s)>>(64-h))*pow(x>>v2(x),-1,1<<h))&mask(h)
        l=mix_stages(s^S)[-1];r=mix_stages((s^S)+G)[-1]
        r0=(rot((l+r)&M,17)+l)&M
        l1,h1=advance(l,r);r1=(rot((l1+h1)&M,17)+l1)&M
        assert (known&mask(32))==((r1>>32)|1)
        assert ((known>>32)+(r1>>63))&mask(h-32)==(r0>>32)&mask(h-32)
        assert (rot((r0-l)&M,47)-l)&M==r
    print('one-axis partial ++ inversion native cases',5000)
def guard_stats():
    stats={g:[0,0] for g in [1,4,8,14,15]}
    for _ in range(100000):
        u=rng.getrandbits(64); l,h=advance(mix_stages(u)[-1],mix_stages(u+G)[-1])
        real=((rot((l+h)&M,17)+l)&M)>>32 | 1
        for g,tot in stats.items():
            a=(l>>(15-g))+(h>>(15-g))+(l>>(32-g))
            vmax=1 if g==15 else 2
            out={(((a+c)>>g)&mask(32))|1 for c in range(vmax+1)}
            assert real in out
            tot[0]+=len(out)>1; tot[1]+=real!=(((a>>g)&mask(32))|1)
    print('guard (g,ambiguous,incorrect-if-unguarded) per 100000 native r1',stats)
def cosets():
    # Independent GF(2) dimension of residual high input freedom on each allowed suffix.
    for q in range(5,26):
        for j in range(30+q,61):
            basis={}
            for k in range(j,64):
                y=1<<k
                v=(y^(y>>30)^(y>>60))&mask(q)
                while v:
                    bit=v.bit_length()-1
                    if bit not in basis:
                        basis[bit]=v
                        break
                    v^=basis[bit]
            assert 64-j-len(basis)==60-j
    low=G&mask(29); mid=(G>>30)&mask(29)
    assert G>>29&1 and G>>59&1
    print('aligned pair exact numerator / 2^58',low*(mid+1),'fraction',low*(mid+1)/2**58)
    # Smaller carry fields reproduce the same aligned-pair counting argument exhaustively.
    for j,k,n in [(1,4,8),(2,6,9),(3,7,10)]:
        for g in range(1,1<<n,2):
            if not (g>>j&1 and g>>k&1): continue
            m=(1<<j)|(1<<k)
            for q in range(0,j+1):
                for r in range(1<<q):
                    xs=range(r,1<<n,1<<q)
                    hits=sum((((u+g)^((u^m)+g))&mask(n))==m for u in xs)
                    low=g&mask(j); mid=(g>>(j+1))&mask(k-j-1)
                    first=sum(t+low>=1<<j for t in range(r,1<<j,1<<q))
                    assert hits==first*(mid+1)*(1<<(n-k+1))
    print('native coset dimensions all q=5..25 and scaled exact conditional carry counts verified')
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('reference');args=ap.parse_args()
    check_cli(args.reference);fibers();lattice();partial_cones();guard_support();axis();guard_stats();cosets();triangle()
