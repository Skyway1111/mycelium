"""Select on the published calibration blocks and score the untouched eight native sections."""
import argparse
import csv
import functools
import sys
from dataclasses import dataclass
import numpy as np
from charts import HERE, PROD, band, bridge, center, closure, compile_sparse, grid, mask

sys.path.insert(0,str(HERE.parent/"xsetseed_astra_w18_universal_lll"))
from native import sample

U=np.uint64
N=1<<64
I,J=pow(PROD[0],-1,N),pow(PROD[1],-1,N)
G=PROD[2]


@dataclass(frozen=True,order=True)
class Cut:
    kind:str
    top:int
    s:int=0
    w:int=0
    d:int=1
    terms:tuple=()
    v:int=0


@functools.cache
def geometry(cut):
    c=64-cut.top
    if cut.kind!="limbs":
        H=max(37,cut.s) if cut.kind=="scalar" else 37
        side=dict(start=cut.s,width=cut.w,d=cut.d,high=H,terms=cut.terms)
        c,noise,rays,sides=compile_sparse(dict(n=64,top=cut.top,K1=PROD[0],K2=PROD[1],sides=[side,side]))
        pieces=sides[0][-1]
        pre=band(c,cut.top)
        for pos,width,_ in pieces:pre|=band(pos,width)
        erased=closure(pre,27)&mask(H)
        lowcoef=sum(t<<p for p,_,t in pieces if p<H)
    else:
        s=cut.s
        H=s+27
        side=dict(top=cut.top,bands=[(s,cut.w),(H,cut.v)])
        A=center(J,1<<27)
        C=center((J-A)>>27,1<<(c-H))
        cfg=bridge.compile_chart(dict(n=64,K1=PROD[0],K2=PROD[1],G=G,kind="limbs",A=A,C=C,sides=[side,side]))
        enc=cfg.sides[0]
        pre=band(c,cut.top)|band(s,enc[4])|band(H,enc[7])
        erased=closure(pre,27)&mask(H)
        # H >= 37. Each homogeneous digit and the signed low-limb carry
        # have diameter at most the published single-branch radius.
        noise=cfg.noise
        rays=tuple((v,r//2) for v,r in cfg.rays)
        lowcoef=0
    axes=tuple((U(q),U(r)) for q,r in grid(c,noise,rays) if r<1<<(c-1))
    return H,erased,lowcoef,axes


@functools.cache
def low_pairs(m):
    size=1<<m
    allowed=np.zeros((size,size),dtype=bool)
    low=G&mask(30)
    for x in range(size):
        c0=(x+low)>>30
        c1=(x+(mask(30)^mask(m))+low)>>30
        for y in range(size):
            for carry in range(c0,c1+1):
                allowed[x^y,((x+low)^(y+(G>>30)+carry))&mask(m)]=True
    return allowed


def compare(cut,data):
    H,erased,lowcoef,axes=geometry(cut)
    cap=64-cut.top
    full=U(mask(cap))
    saved=U(mask(H)^erased)
    high=U(mask(cap)^mask(H))
    holes=band(cap,cut.top)|band(cut.s,cut.w)
    if cut.v:holes|=band(cut.s+27,cut.v)
    def labels(x):
        exterior=(x&U(mask(64)^holes))[:,None]
        v=np.arange(1<<(cut.w+cut.v),dtype=U)
        u=v&U(mask(cut.w))
        raw=(u<<U(cut.s))|((v>>U(cut.w))<<U(cut.s+27)) if cut.v else u<<U(cut.s)
        residue=u%U(cut.d) if cut.kind!="limbs" else U(0)
        quotient=u//U(cut.d)
        ref=(exterior+(residue<<U(cut.s)))*U(J)
        w=((exterior+raw)*U(J))&full
        y=(w^(w>>U(27))^(w>>U(54)))&saved
        anchor=y|((ref+U(lowcoef%N)*quotient)&high)
        return np.sort((anchor*U(I))&full,axis=1)
    a,b,plants=data
    l,h=labels(a),labels(b)
    posts=sum(len(v)+np.count_nonzero(v[:,1:]!=v[:,:-1]) for v in (l,h))
    cover=min(6,(erased&-erased).bit_length()-1 if erased else 6)
    allow=low_pairs(cover)
    if not axes and allow.all():
        return (len(l),len(l)),int(posts),holes.bit_count(),cover
    def thin(v):
        kept=np.r_[True,np.any(v[:,1:]!=v[:,:-1],axis=0)]
        return v[:,kept]
    l,h=thin(l),thin(h)
    batch=min(512,max(1,(1<<19)//(l.shape[1]*h.shape[1])))
    hits,filtered=[],[]
    for start in range(0,len(l),batch):
        ls=l[start:start+batch,:,None];rs=h[start:start+batch,None,:]
        diff=rs-ls-U(G)
        good=np.ones(diff.shape,dtype=bool)
        for q,rad in axes:
            z=diff*q&full
            good &= np.minimum(z,(-z)&full)<=rad
        hits.append(np.any(good,axis=(1,2)))
        ok=allow[(ls&U(mask(cover))).astype(int),(rs&U(mask(cover))).astype(int)]
        filtered.append(np.any(good&ok,axis=(1,2)))
    plain,covered=np.concatenate(hits),np.concatenate(filtered)
    assert plain[plants].all() and covered[plants].all()
    return (int(plain.sum()),int(covered.sum())),int(posts),holes.bit_count(),cover


def options(quick=False):
    for k in range(3,11):yield Cut("top",k)
    for k in range(0,10):
        for p in ([6,14] if quick else [3,4,5,6,7,8,9,10,11,12,13,14,16,19,23,27]):
            s=64-k-p
            if s<37:continue
            dens={1, min(range(1,32,2),key=lambda d:abs(center(d*J,1<<p)))}
            if not quick:
                dens.update(d for d in range(3,32,2)
                            if abs(center(d*J,1<<p))<min(abs(center(e*J,1<<p)) for e in range(1,d,2)))
            for w in range(1,min(p,5)+1):
                for d in sorted(dens):
                    if d>mask(w) and d!=min(dens-{1},default=0):continue
                    yield Cut("scalar",k,s,w,d,((0,center(d*J,1<<p)),))
        s=37-k
        for w in range(1,5):
            for d in (1,3,5,7,13):
                z=mask(w)//d
                if z==0:continue
                for off in range(k,27):
                    val=center(d*J,1<<27)
                    low=center(val,1<<off)
                    rest=(val-low)>>off
                    if low and abs(low)*z<=1<<k:
                        yield Cut("split",k,s,w,d,((0,low),(off,rest)))
        for s in ([12,27] if quick else [10,11,12,14,17,20,23,26,27,28,29,30,31,32]):
            if s+27>=64-k:continue
            for w in range(1,5):
                for v in range(1,min(4,64-k-s-27)+1):
                    yield Cut("limbs",k,s,w,1,(),v)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--quick",action="store_true")
    args=ap.parse_args()
    cal=sample(180718,2,8)
    hold=sample(180719,8,11)
    best={}
    counts={}
    for cut in options(args.quick):
        if not args.quick or cut.kind!="split" or cut.d<4:
            hit,posts,k,_=compare(cut,cal)
            groups=[cut.kind]
            if cut==Cut("limbs",0,12,4,1,(),4):groups.append("Wave 19 shifted point")
            if cut.kind=="scalar" and cut.s+cut.w<64-cut.top:
                groups.append("scalar separated")
                if 1<cut.d<=mask(cut.w):groups.append("scalar divided")
            for group in groups:
                counts[group]=counts.get(group,0)+1
                for cov in (0,1):
                    key=group,cov
                    fit=(hit[cov]+posts/2**k,posts,cut)
                    if key not in best or fit<best[key]:best[key]=fit
    w=csv.writer(sys.stdout,lineterminator="\n")
    w.writerow(("family","low_cover","settings","top","s","lower_width","upper_width","den","terms",
                "visible_used","cal_hits","hold_hits","hold_pairs","unary_posts","unit_work"))
    for (kind,cov),(_,_,cut) in sorted(best.items()):
        ht,posts,k,m=compare(cut,hold)
        hc=compare(cut,cal)[0][cov]
        score=(ht[cov]+posts/2**k)/len(hold[0])
        w.writerow((kind,cov,counts[kind],cut.top,cut.s,cut.w,cut.v,cut.d,str(cut.terms),
                    m if cov else 0,hc,ht[cov],len(hold[0]),posts,f"{score:.8f}"))
        if kind=="top" and not cov:
            assert cut.top==6 and ht[0]==254 and posts==32768


if __name__=="__main__":main()
