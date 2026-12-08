"""Refined physical tiles, limb-difference witnesses and cyclic cut certificates."""
from bisect import bisect_left, bisect_right
from collections import defaultdict
from pathlib import Path
from random import Random
import argparse
import math
import sys
import numpy as np

sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'xsetseed_astra_w15_crossjoin'))
from certify import flats, mask, mix, near, undo

def circular(sorted_list,center,radius,mod):
    if 2*radius+1>=mod:
        yield from sorted_list
        return
    lo,hi=(center-radius)%mod,(center+radius)%mod
    for x,y in ([(lo,hi)] if lo<=hi else [(0,hi),(lo,mod-1)]):
        yield from sorted_list[bisect_left(sorted_list,(x,)):bisect_right(sorted_list,(y,float('inf')))]

def tiles(n,case):
    rng=Random(n*1621+case)
    a,b=(30*n+32)//64,(27*n+32)//64
    k=n-2*b; N=1<<k
    kr=max(1,k-(1 if n!=64 else (2 if case!=2 else 3)))
    d=k-kr; s=k-kr; m=1<<(n-kr); P=1<<n; W=2*mask(n-a)
    dr,dc=((11,11),(12,11),(12,15))[case]
    rr=max(1,(dr*n+32)//64); cc=max(1,(dc*n+32)//64)
    r=((1<<(rr-1))|rng.getrandbits(rr-1)|1)*(-1 if case==1 else 1)
    c=((1<<(cc-1))|rng.getrandbits(cc-1))*(-1 if case!=1 else 1)
    I=(((r+(c<<b))&mask(2*b))|(rng.getrandbits(k)<<(2*b)))
    J=rng.getrandbits(n)|1; G=rng.getrandbits(n)
    K,D=pow(I,-1,P),pow(J,-1,P)
    seed=rng.getrandbits(n); F=lambda u:mix(u,K,D,n,a,b)
    L=[F(seed)^v for v in flats(n,k,rng)]
    H=[F(seed+G)^v for v in flats(n,k,rng)]
    # Both axes are transverse. The last case has deficient cross projections on top digits.
    lh=[(v^(v<<1))&mask(k) for v in range(N)]
    rh=[(v^(v>>1))&mask(k) for v in range(N)]
    if case==2: lh=[v&~1 for v in lh];rh=[v>>1 for v in rh]
    left,right=defaultdict(list),defaultdict(list)
    for i in range(N):
        left[lh[i]&mask(d)].append(i); right[rh[i]&mask(d)].append(i)
    clear=(mask(kr)<<s)|(mask(kr)<<(s+b))
    def center(x):
        return I*(undo((J*x)%m,b)&~clear)%m
    radius=W+(mask(kr)<<s)*(abs(r)+(1<<b)*(abs(r)+abs(c)))
    returned=set(); count=posts=0
    def verify(i,j):
        x=L[i]^(rh[j]<<(n-k)); y=H[j]^(lh[i]<<(n-k))
        return near(I*(undo(J*y%P,b)-undo(J*x%P,b))-G,P)<=W
    for i0,aa in left.items():
        for j0,bb in right.items():
            ls=sorted((center(L[i]^(j0<<(n-k))),i) for i in aa)
            posts+=len(aa)+len(bb)
            for j in bb:
                query=(center(H[j]^(i0<<(n-k)))-G)%m
                for _,i in circular(ls,query,radius,m):
                    count+=1
                    if verify(i,j): returned.add((i,j))
    # Independent full-word reference, vectorized over rows.
    fine_mod=1<<b
    def fine_base(z):
        return undo((J*z)&mask(n-k),b)&(mask(b)^mask(k))
    bins=[fine_base(x)//N for x in L]
    occupied=sorted(set(bins)); colors=max(2,1<<(a//4))
    per=(len(occupied)+colors-2)//(colors-1)
    palette=np.full(fine_mod//N,-1,dtype=np.int32)
    for j,v in enumerate(occupied): palette[v]=j//per
    lc=palette[bins]; postings=defaultdict(set)
    for j,y in enumerate(H):
        h=(fine_base(y)-K*G)%fine_mod
        for v in {h//N,((h+N-1)%fine_mod)//N}:
            if palette[v]>=0: postings[int(palette[v])].add(j)
    same=fine_proposals=0
    ref=set(); hj=np.array(H,dtype=np.uint64); hh=np.array(rh,dtype=np.uint64)<<(n-k)
    for i in range(N):
        x=((np.uint64(L[i])^hh)*J)&mask(n)
        y=((hj^np.uint64(lh[i]<<(n-k)))*J)&mask(n)
        yl=x^(x>>b)^(x>>(2*b)); yh=y^(y>>b)^(y>>(2*b))
        true_left=palette[(yl%fine_mod)//N]
        assert np.all(true_left==lc[i])
        selected=np.flatnonzero(true_left==palette[((yh-((K*G)%fine_mod))%fine_mod)//N])
        assert all(int(j) in postings[int(lc[i])] for j in selected)
        same+=len(selected);fine_proposals+=len(postings[int(lc[i])])
        delta=((yh-yl)*I-G)&mask(n)
        ref.update((i,int(j)) for j in np.flatnonzero(np.minimum(delta,(-delta)&mask(n))<=W))
    assert ref==returned and (0,0) in ref
    return [n,case,kr,posts,N*N,count,len(ref),fine_proposals,same]

def witness(n,delta,ell,g,full_sum=True):
    b=(27*n+32)//64; p=n-2*b-delta; L=ell+g; j=max(0,p+L-b)
    P=1<<n; B=1<<b; m=1<<(n-delta); R=(1<<(g-1))+3; J=R*(1+B)
    assert L<=b and g-1>=p+ell and g>=ell+2 and R>=1<<delta
    k2=pow(J,-1,P)
    S=(mask(ell)<<p)|(mask(ell)<<(p+b))|(mask(delta)<<(p+2*b))
    w0=(mask(L)-R)//2
    diffs=[]; checked=0
    for tag in range(1<<j):
        t=next(i for i in range(0,1<<p,3) if (i&mask(j))==tag)
        upper=np.arange(1<<L,dtype=np.uint64)
        w=np.uint64(t|(w0<<p))|(upper<<(p+b))
        wp=w+np.uint64(R<<p)
        x=(w*k2)&mask(n); xp=(wp*k2)&mask(n)
        good=((x>>(p+b))&mask(ell))!=0
        assert np.all(((x^xp)[good]&(mask(n)^S))==0)
        y=w^(w>>b)^(w>>(2*b)); yp=wp^(wp>>b)^(wp>>(2*b))
        diff=(yp[good]-y[good])&mask(n-delta)
        main=((w0^upper[good])&mask(L)).astype(np.int64)
        spill=(tag^(main>>(b-p)))&mask(j)
        predicted=((mask(L)-2*main)<<p)+mask(j)-2*spill
        assert np.all(diff==(predicted.astype(np.uint64)&mask(n-delta)))
        diffs.append(diff); checked+=len(w)
    ldiff=np.unique(np.concatenate(diffs))
    assert len(ldiff)>=((1<<L)-(1<<(L-ell)))*(1<<j)//(2 if L==b else 1)
    second=[]; high=set()
    for z in range(1<<ell):
        for top in range(1<<delta):
            w=(R*z<<(p+b))|(top<<(p+2*b))
            x=w*k2&(P-1); assert not x&~S
            y=undo(w,b)%m; second.append(y); high.add(y>>(p+b))
    assert len(high)==len(second)
    count=len(ldiff)*len(second)
    if full_sum:
        combined={int(z+y)%m for y in second for z in ldiff}
        assert len(combined)*5>=count
        union=len(combined)
    else:
        # At native heights the upper-digit groups are far apart. Verify their disjoint
        # quotient bins, then count the entire union using one small group at a time.
        union=0; seen=set();step=1<<delta
        for k in range(0,len(second),step):
            vals=np.unique(np.concatenate([(ldiff+z)&(m-1) for z in second[k:k+step]]))
            bins={int(z) for z in np.unique(vals>>(p+b))}
            assert not bins&seen
            seen.update(bins);union+=len(vals)
        assert union*5>=count
    return [n,delta,ell,g,j,checked,len(ldiff),len(second),count,union]

def cuts(n):
    rng=Random(n*1631); s=min(n-1,max(4,math.ceil(2*math.log2(n))))
    taps=sorted(rng.sample(range(1,n),s))
    kernel=np.zeros(2*n)
    for e in taps: kernel[e]=kernel[-e]=1
    eig=max(abs(np.fft.fft(kernel)[1:])); checked=0
    masks=range(1<<n) if n<=16 else (rng.getrandbits(n) for _ in range(2048))
    for S in masks:
        N=S.bit_count()
        if 4*N<n or 4*N>3*n: continue
        cut=n-N
        A=S&mask(cut); B=(mask(n)^S)&~mask(cut)
        cnt=sum(((A<<e)&B).bit_count() for e in taps)
        z=A.bit_count()*B.bit_count()
        assert abs(cnt-s*z/n)<=eig*math.sqrt(z)+1e-7
        checked+=1
    suffix=mask(n)^mask(n//2)
    assert not any((suffix<<e)&(mask(n)^suffix) for e in taps)
    return [n,s,checked,len(taps)]

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['tiles','witness','cuts'])
    ap.add_argument('widths',nargs='*',type=int)
    args=ap.parse_args()
    print({'tiles':'n,case,refined_width,records,oracle_pairs,proposals,interval_hits,fine_proposals,same_cell',
           'witness':'n,top,digit,height,spill,word_pairs,lower_differences,upper_digits,products,distinct_sums',
           'cuts':'n,taps,tested_cuts,positive_lengths'}[args.mode],flush=True)
    for n in args.widths or [*range(12,25),64]:
        if args.mode=='tiles': rows=[tiles(n,i) for i in range(3)]
        elif args.mode=='cuts': rows=[cuts(n)]
        elif n==64: rows=[witness(n,d,4,15,False) for d in (0,1)]
        else:
            b=(27*n+32)//64
            rows=[witness(n,n-2*b-1,1,b-2)]
        for row in rows: print(*row,sep=',',flush=True)
