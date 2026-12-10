"""Projected joins on actual singular affine fibers with shared raw directions."""
from collections import defaultdict
from random import Random
import sys
from certify import Thick, Packed, bits, circuit, mask, mix, near, subs, undo, xor_cut

def basis_add(base,x):
    while x:
        p=x.bit_length()-1
        if p not in base:
            base[p]=x
            return True
        x^=base[p]
    return False

def affine(n,S,x0,y0,rng,full):
    M=mask(n)
    forbidden=next(j for j in range(n) if not (S>>j&1))
    admiss=M^(1<<forbidden)
    basis={}; cols=[]
    def add(x,y):
        z=((x&admiss)<<n)|(y&admiss)
        if basis_add(basis,z): cols.append(z)
    add(S&-S,S&-S)
    for side in range(2):
        for _ in range(2):
            before=len(cols)
            while len(cols)==before:
                z=rng.getrandbits(n)
                if side: add(z&S,rng.getrandbits(n))
                else: add(z,rng.getrandbits(n)&S)
    while len(cols)<n: add(rng.getrandbits(n),rng.getrandbits(n))
    assert len(cols)==n  # annihilator has rank n; both projections have a zero row
    chosen=cols if full else cols[:7]
    span=[(x0<<n)|y0]
    for v in chosen: span += [z^v for z in span]
    return [(z>>n,z&M) for z in span]

def run(n,mode,rng):
    P=1<<n; a=(30*n+32)//64; b=(27*n+32)//64; h=n-2*b
    I=rng.getrandbits(n)|1; G=rng.getrandbits(n)
    W=2*mask(n-a)
    if mode=='thick':
        g=max(1,(14*n+32)//64); l=max(1,(a+3*(3*b-n)-4*g+3)//7)
        delta=max(0,(a-4*(3*b-n)+3*g+3)//7); R=(1<<g)-1
        J=(R*pow((1<<b)-1,-1,1<<(2*b))&mask(2*b)) | (rng.getrandbits(h)<<(2*b))
        c=Thick(n,g,l,delta,1,R,J,I,G)
        S=c.S; ext=mask(n)^S
        # Positive R, H=Q=1 imply shifts -Ru and -R(u+v)-c.
        # Each high-block displacement belongs to these exact short lists.
        cnt=c.B//c.D
        def anchors(raw):
            return {c.anchor(raw,(u%cnt,v%cnt)) for u in (-1,0) for v in (-3,-2,-1,0,1)}
        def hits(left,right): return c.good(I*(right-left)-G)
    else:
        S=(1<<h)|(1<<(h+b)); ext=mask(n)^S
        di={0:-1,b:1,2*b:1}; one={0:1}
        A,B=(di,one) if n%2 else (one,di)
        num=lambda a:sum(s*(1<<j) for j,s in a.items())
        J=num(A)*pow(num(B),-1,P)%P
        def anchors(raw):
            ws=circuit(n,S,raw,A,B,0,n,True)
            return set().union(*(xor_cut(n,S,w,b,True) for w in ws))
        if n!=64:
            pp=Packed(P,1<<(n-a),W,[(I<<h,1),(I<<(h+b),1)])
            def hits(left,right): return pp.address(I*right-G) in pp.neighbors[pp.address(I*left)]
        else:
            ray=[I*((i<<h)+(j<<(h+b))) for i in (-1,0,1) for j in (-1,0,1)]
            def hits(left,right): return any(near(I*(right-left)-G-v,P)<=W for v in ray)
    F=lambda u:mix(u,pow(I,-1,P),pow(J,-1,P),n,a,b)
    inv=lambda x:undo(I*undo(J*x%P,b)%P,a)
    seed=rng.getrandbits(n)
    pairs=affine(n,S,F(seed),F(seed+G),rng,n==12)
    graph=defaultdict(list)
    for x,y in pairs: graph[x&ext,y&ext].append((x,y))
    tagged={}
    for p in graph:
        for x in p:
            if x not in tagged: tagged[x]=sorted(anchors(x))
    neighbors=defaultdict(set)
    for x,y in graph: neighbors[x].add(y)
    products=0
    for rights in {frozenset(s) for s in neighbors.values()}:
        lefts=[x for x in neighbors if neighbors[x]==rights]
        products+=len(lefts)*len(rights)
    assert products==len(graph)
    ans=set(); attempts=passed=0
    for (x0,y0),points in graph.items():
        accepted=False
        for l in tagged[x0]:
            for r in tagged[y0]:
                attempts+=1
                if hits(l,r):
                    accepted=True
                    break
            if accepted: break
        if accepted:
            passed+=1
            for x,y in points:
                u=inv(x)
                if F(u+G)==y: ans.add(u)
    if n==12:
        physical=set(pairs)
        ref={u for u in range(P) if (F(u),F(u+G)) in physical}
    else:
        ref={inv(x) for x,y in pairs if F(inv(x)+G)==y}
    assert seed in ref and ans==ref
    return len(pairs),len(graph),len(pairs)//len(graph),attempts,passed,len(ans)

if __name__=='__main__':
    widths=list(map(int,sys.argv[1:])) or [*range(12,25),64]
    print('n,algorithm,physical_pairs,projected_bases,shared_completions,queries,live_bases,seeds',flush=True)
    for n in widths:
        rng=Random(0x15AC+n)
        for mode in ('sparse','thick'):
            print(n,mode,*run(n,mode,rng),sep=',',flush=True)
