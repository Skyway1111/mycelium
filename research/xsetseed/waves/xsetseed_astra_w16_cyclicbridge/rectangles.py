"""Crossed horizontal/vertical interval reporter for arbitrary observation columns."""
from bisect import bisect_left
from collections import defaultdict
from random import Random
import argparse
from shifted import image, lists, mix, segments, subwords, windows
from strip import solutions

def quotient(columns):
    pivots={}
    for z in columns:
        while z:
            j=z.bit_length()-1
            if j not in pivots:
                pivots[j]=z;break
            z^=pivots[j]
    pivots=sorted(pivots.items(),reverse=True)
    def reduce(z):
        for j,p in pivots:
            if z>>j&1:z^=p
        return z
    return reduce

def intersections(horizontal,vertical):
    if not horizontal or not vertical:return
    ys=sorted({y for _,_,y,_,_ in horizontal})
    size=1<<(len(ys)-1).bit_length()
    counts=[0]*(2*size); leaves=[set() for _ in ys]; events=[]
    for j,(lo,hi,y,raw,carry) in enumerate(horizontal):
        events.extend(((lo,1,j),(hi,0,j)))
    events.extend((x,2,j) for j,(x,_,_,_,_) in enumerate(vertical))
    for _,kind,j in sorted(events):
        if kind!=2:
            y=bisect_left(ys,horizontal[j][2]); k=y+size
            if kind: leaves[y].add(j)
            else: leaves[y].remove(j)
            while k: counts[k]+=1 if kind else -1;k//=2
        else:
            _,lo,hi,ub,eb=vertical[j]
            i,jj=bisect_left(ys,lo),bisect_left(ys,hi)
            stack=[(1,0,size)]
            while stack:
                k,a,b=stack.pop()
                if not counts[k] or b<=i or a>=jj:continue
                if b-a==1:
                    for h in leaves[a]:
                        yield horizontal[h][3],ub,horizontal[h][4],eb
                else:
                    c=(a+b)//2;stack.extend(((2*k,a,c),(2*k+1,c,b)))

def crossed(n,k1,k2,g,base,free,ml,mh,target,span,d,counts):
    """Two half-open windows; A owns [d,max window end) modulo a."""
    a,b=(30*n+32)//64,(27*n+32)//64; full=(1<<n)-1
    exterior=[v for cols,(s,c) in zip((ml,mh),span) for j,v in enumerate(cols) if not s<=j<c]
    reduce=quotient(exterior)
    cols=[[reduce(z) for z in mat[s:c]] for mat,(s,c) in zip((ml,mh),span)]
    t=reduce(target); opts=[]
    for i,(s,c) in enumerate(span):
        private=quotient(cols[1-i])
        live=solutions([private(x) for x in cols[i]],private(t))
        opts.append([(image(z,cols[i])^(t if i else 0),windows(k2,s,c-s,z)) for z in live])
    A,B=lists(n,a,g,k1,base,free,d,max(c for s,c in span))
    bm=(1<<b)-1
    for tr in A.keys()&B.keys():
        mods=[1<<c for s,c in span]
        lower=[{e[0]%mods[0] for e in B[tr]},{e[1]%mods[1] for e in A[tr]}]
        posts=[defaultdict(list),defaultdict(list)]
        for i,recs in enumerate((A[tr],B[tr])):
            m=mods[i]; mo=mods[1-i]
            for l,h,u in recs:
                v=(l,h)[i]; other=(h,l)[i]
                for guess in lower[i]:
                    pair=(guess,other%mo) if not i else (other%mo,guess)
                    for tag,blocks in opts[i]:
                        group=posts[i][(*pair,tag)]
                        for cin in (0,1):
                            for lo,hi in segments(blocks,(guess+v)%m,(v>>b)+cin,m):
                                fixed=(other>>b)%mo
                                group.append((lo,hi,fixed,u,cin) if not i else (fixed,lo,hi,u,cin))
                                counts[i]+=1
        aa={u:(l,h) for l,h,u in A[tr]}
        bb={u:(l,h) for l,h,u in B[tr]}
        for key in posts[0].keys()&posts[1].keys():
            for ua,ub,e,f in intersections(posts[0][key],posts[1][key]):
                counts[2]+=1
                if any((((x&bm)+(y&bm))>>b)!=c for x,y,c in zip(aa[ua],bb[ub],(e,f))):
                    continue
                u=ua|ub
                if image(mix(u,n,k1,k2),ml)^image(mix((u+g)&full,n,k1,k2),mh)==target:
                    yield u

def check(n):
    rng=Random(61800+n); full=(1<<n)-1; a=(30*n+32)//64;b=(27*n+32)//64
    p=2 if n<20 else 3
    span=[(2,2+p),(1,1+p)]; d=1
    ml=[0]*n;mh=[0]*n
    ml[2]=1;mh[1]=2
    for j in range(1,p):ml[2+j]=mh[1+p-j]=1<<(1+j)
    r=p+1
    ext=[(mat,j) for mat,(s,c) in zip((ml,mh),span) for j in range(n) if not s<=j<c]
    rng.shuffle(ext)
    for i,(mat,j) in enumerate(ext):
        mat[j]=(1<<(r+i)) if i<n-r else rng.getrandbits(n-r)<<r
    # Invertible row shear mixes private, mixed and exterior rows.
    ml=[(x^(x<<1))&full for x in ml];mh=[(x^(x<<1))&full for x in mh]
    k1=rng.getrandbits(n)|1; k2=rng.getrandbits(n)|1;g=rng.getrandbits(n)
    seed=rng.getrandbits(n)
    free=sum(1<<j for j in rng.sample(range(n),min(n,11 if n==64 else 9)))
    base=seed&~free
    def syndrome(z):return image(mix(z,n,k1,k2),ml)^image(mix((z+g)&full,n,k1,k2),mh)
    target=syndrome(seed);stats=[0,0,0]
    ref={base|s for s in subwords(free) if syndrome(base|s)==target}
    ans=set()
    for raw in crossed(n,k1,k2,g,base,free,ml,mh,target,span,d,stats):
        assert raw not in ans
        ans.add(raw)
    assert ans==ref and seed in ans
    return n,1<<free.bit_count(),*stats,len(ans)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('widths',nargs='*',type=int)
    print('n,oracle_seeds,horizontal_postings,vertical_postings,intersections,answers',flush=True)
    for n in ap.parse_args().widths or [*range(12,25),64]:
        print(*check(n),sep=',',flush=True)
