"""Packed prefix join for the whole lifted middle-word displacement."""
from collections import defaultdict
from itertools import product
import numpy as np
from hulls import Elim, pos, shifts
from solvers import cut_windows
from audit import domain, forward, table, vinv, vmul

U = np.uint64


class Digits:
    def __init__(self, runs):
        self.runs=runs
        self.width=[hi-lo for lo,hi in runs]
        self.offset=list(np.cumsum([0]+self.width[:-1],dtype=int))
        self.size=1<<sum(self.width)

    def project(self, value, rounded=False):
        v=np.asarray(value,dtype=U)
        result=np.zeros_like(v)
        for (lo,hi),off in zip(self.runs,self.offset):
            z=v>>lo
            if rounded and lo:
                rem=v & U((1<<lo)-1)
                half=U(1<<(lo-1))
                z=z+((rem>half)|((rem==half)&((z&1)!=0))).astype(U)
            result |= (z & U((1<<(hi-lo))-1)) << int(off)
        return result

    def add(self, a, b, sign=1):
        a,b=np.asarray(a,dtype=U),np.asarray(b,dtype=U)
        result=np.zeros(np.broadcast_shapes(a.shape,b.shape),dtype=U)
        for w,off in zip(self.width,self.offset):
            off=int(off)
            v=(a>>off)+(b>>off) if sign==1 else (a>>off)-(b>>off)
            result |= (v & U((1<<w)-1)) << off
        return result


def radial_parameters(n,k1,r,J,Q,t,group):
    """All distinct nearest-grid projections before the bounded grid noise."""
    width=2*t*J+1
    count=width*(2*t*Q+1)
    seen=[]
    for start in range(0,count,1<<17):
        idx=np.arange(start,min(count,start+(1<<17)),dtype=np.int64)
        j=(idx%width-t*J).astype(U)
        q=(idx//width-t*Q).astype(U)
        delta=U(k1)*(j+(q<<r))
        seen.append(np.unique(group.project(delta,True)))
    return np.unique(np.concatenate(seen))


def interval_masks(lo,hi,bits):
    """Dyadic masks for a circular half-open integer interval."""
    mod=1<<bits
    if hi-lo>=mod:
        return [(0,0)]
    start=lo%mod
    end=start+hi-lo
    ranges=[(start,min(end,mod))]
    if end>mod:
        ranges.append((0,end-mod))
    pieces=[]
    for l,u in ranges:
        while l<u:
            stride=min((l&-l) if l else mod,1<<((u-l).bit_length()-1))
            pieces.append((mod-stride,l))
            l+=stride
    return pieces


def intersection(first,second):
    return [(m|v,x|y) for m,x in first for v,y in second if not ((x^y)&m&v)]


def unit_support(r,J,Q,t,group):
    """Exact sparse membership when K1 is one at the observed precision."""
    top=group.runs[-1][1]
    assert r<=top
    A,B=t*J,t*Q
    source=interval_masks(-(B<<r)-A,(B<<r)+A+1,top)
    source=intersection(source,interval_masks(-A,A+1,r))
    def member(tag):
        possible=source
        for (lo,hi),off in reversed(list(zip(group.runs,group.offset))):
            d=(int(tag)>>int(off))&((1<<(hi-lo))-1)
            rad=3*t-1 if lo else 0
            def first(v):
                return (v<<lo)-(1<<(lo-1))+(v&1) if lo else v
            window=interval_masks(first(d-rad),first(d+rad+1),hi)
            possible=intersection(possible,window)
            if not possible:
                return False
        return True
    return lambda tags:np.fromiter((member(z) for z in tags),bool,len(tags))


def support(n,k1,r,J,Q,t,group,sparse):
    if sparse and r<=group.runs[-1][1] and k1 % (1<<group.runs[-1][1])==1:
        return None,unit_support(r,J,Q,t,group)
    anchors=radial_parameters(n,k1,r,J,Q,t,group)
    radius=3*t-1
    if not sparse:
        sizes=[1<<w for w in group.width]
        bitmap=np.zeros(group.size,dtype=bool)
        bitmap[anchors]=True
        bitmap=bitmap.reshape(sizes[::-1])
        for i,(lo,_) in enumerate(group.runs):
            if lo:
                axis=len(sizes)-1-i
                old=bitmap
                bitmap=old.copy()
                for off in range(1,min(radius,sizes[i]//2)+1):
                    bitmap |= np.roll(old,off,axis=axis) | np.roll(old,-off,axis=axis)
        flat=bitmap.ravel()
        return np.flatnonzero(flat).astype(U),lambda tags: flat[tags]

    # Only occupied native tags are needed. Range buckets use exact integer wrap.
    sides=[1<<w for w in group.width]
    cells=[min(side,1<<(2*radius+1).bit_length()) if lo else 1 for side,(lo,_) in zip(sides,group.runs)]
    def coords(tag):
        return tuple((int(tag)>>int(off))&(side-1) for off,side in zip(group.offset,sides))
    buckets=defaultdict(list)
    for word in anchors:
        point=coords(word)
        buckets[tuple(x//c for x,c in zip(point,cells))].append(point)
    def member(word):
        p=coords(word)
        options=[]
        for x,cell,side,(lo,_) in zip(p,cells,sides,group.runs):
            R=radius if lo else 0
            options.append({(z%side)//cell for z in (x-R,x,x+R)})
        for key in product(*options):
            for pt in buckets.get(key,()):
                if all(min((x-y)%side,(y-x)%side)<= (radius if lo else 0)
                       for x,y,side,(lo,_) in zip(p,pt,sides,group.runs)):
                    return True
        return False
    return None,lambda tags:np.fromiter((member(w) for w in tags),bool,len(tags))


def cells(n,k1,r,J,Q,group,seen):
    sparse=group.size>1<<19
    two,member2=support(n,k1,r,J,Q,2,group,sparse)
    five,member5=support(n,k1,r,J,Q,5,group,sparse)
    universe=np.unique(seen) if sparse else np.arange(group.size,dtype=U)
    owners=np.full(len(universe),-1,dtype=np.int64)
    centers=[]
    for i,c in enumerate(universe):
        if owners[i]!=-1:
            continue
        cid=len(centers)
        centers.append(int(c))
        if sparse:
            slots=np.flatnonzero(owners<0)
            slots=slots[member2(group.add(universe[slots],c,-1))]
        else:
            slots=group.add(two,c)
            slots=slots[owners[slots]<0]
        owners[slots]=cid
    centers=np.array(centers,dtype=U)
    edges=[]
    for c in centers:
        if sparse:
            edges.append(np.flatnonzero(member5(group.add(centers,c,-1))))
        else:
            # Iterate the bounded dilate rather than all center pairs.
            dest=group.add(five,c)
            ids=owners[dest]
            edges.append(ids[centers[ids]==dest])
    return (lambda tags:owners[np.searchsorted(universe,tags)] if sparse else owners[tags]),edges


def add_low(digit,L,upper):
    return min(1<<L,digit+upper)


def exception_mask(u,g,a,r,L):
    lo=(1<<L)-1
    mod=(1<<r)-1
    return ((u&U(lo))>=U((1<<L)-add_low(g&mod,L,0))) | (
        ((u>>a)&U(lo))>=U((1<<L)-add_low((g>>a)&mod,L,1)))


def exception_chunks(n,g,r,L):
    a,_=shifts(n)
    for lane in (0,a):
        bound=add_low((g>>lane)&((1<<r)-1),L,int(lane!=0))
        total=bound<<(n-L)
        for start in range(0,total,1<<17):
            ids=np.arange(start,min(total,start+(1<<17)),dtype=U)
            digit=(ids>>(n-L))+U((1<<L)-bound)
            rest=ids&U((1<<(n-L))-1)
            x=(rest&U((1<<lane)-1))|(digit<<lane)|((rest>>lane)<<(lane+L))
            if lane:
                x=x[(x&U((1<<L)-1))<U((1<<L)-add_low(g&((1<<r)-1),L,0))]
            yield x


def run_bad(u,g,a,h,r,z):
    mask=(1<<z)-1
    result=np.zeros_like(u,dtype=bool)
    for lane in (0,a):
        digit=(g>>(lane+h)) & ((1<<(r-h))-1)
        assert digit in (0,(1<<(r-h))-1)
        result |= ((u>>(lane+h)) & U(mask)) == U(0 if digit else mask)
    return result


def run_exceptions(n,g,a,h,r,z):
    mask=(1<<z)-1
    for lane in (0,a):
        start=lane+h
        value=0 if ((g>>start)&1) else mask
        free=((1<<n)-1) ^ (mask<<start)
        for u in domain(value<<start,free):
            if lane:
                previous=0 if ((g>>h)&1) else mask
                u=u[((u>>h)&U(mask))!=U(previous)]
            yield u


def join(n,k1,k2,g,left,right,target,p,r,mode,arg,counts,box=None):
    """counts = [prefixes, centers, center links, affine lifts, direct exceptions]."""
    a,b=shifts(n)
    N=1<<n
    mask=N-1
    low=(1<<p)-1
    if box is None:
        box=((0,mask),(0,mask))
    ltab,rtab=table(left),table(right)
    W=2*((1<<(n-a))-1)
    if mode in ('stride','run'):
        if mode=='run':
            h,z=arg
            L=h+z
            assert 0<=h<L<=r<=n-a
            bad=lambda u:run_bad(u,g,a,h,r,z)
            exceptional=lambda:run_exceptions(n,g,a,h,r,z)
        else:
            L=arg
            assert max(g% (1<<r),(g>>a)% (1<<r))<1<<L
            bad=lambda u:exception_mask(u,g,a,r,L)
            exceptional=lambda:exception_chunks(n,g,r,L)
        center=(g>>r)<<r
        J=1<<L
        Q=(W+(1<<r)-1)//(1<<r)+2
    else:
        d=pow(k1,-1,1<<r)*arg% (1<<r)
        center=g+((d-g+(1<<(r-1)))%(1<<r))-(1<<(r-1)) if r else g
        Q=(W+abs(center-g))//(1<<r)
        J=0
    B=k1*center%N
    group=Digits(cut_windows(n,p,n))
    assert group.width
    high=[(side,i) for side,(_,free) in enumerate(box) for i in pos(free&~low)]
    reducer=Elim([(left,right)[side][i] for side,i in high])
    remtab=table([reducer.reduce(1<<i)[0] for i in range(n)])
    codetab=table([reducer.reduce(1<<i)[1] for i in range(n)])
    def records(side):
        base,free=box[side]
        xs=np.concatenate(list(domain(base,free&low)))
        syn=vmul(xs,(ltab,rtab)[side]) ^ U(target if side==0 else 0)
        word=(xs*U(pow(k2,-1,N)))&U(low)
        k=b
        while k<n:
            word^=word>>k
            k*=2
        tags=group.project(word)
        if side==0:
            tags=group.add(tags,group.project(U(B)))
        return xs,vmul(syn,remtab),vmul(syn,codetab),tags
    lx,ls,lc,lt=records(0)
    rx,rs,rc,rt=records(1)
    counts[0]=len(lx)+len(rx)
    owner,edges=cells(n,k1,r,J,Q,group,np.concatenate((lt,rt)))
    counts[1:3]=[len(edges),sum(map(len,edges))]
    lowner,rowner=owner(lt),owner(rt)
    li=np.argsort(lowner,kind='stable')
    ri=np.lexsort((rs,rowner))
    lx,ls,lc=lx[li],ls[li],lc[li]
    rx,rs,rc=rx[ri],rs[ri],rc[ri]
    lb=np.searchsorted(lowner[li],np.arange(len(edges)+1))
    rb=np.searchsorted(rowner[ri],np.arange(len(edges)+1))
    hw=[[1<<i if side==z else 0 for side,i in high] for z in (0,1)]
    # A byte lookup expands high-variable coordinates into physical output bits.
    expand=[table(x) for x in hw]
    if len(high)>58:
        raise ValueError('finite audit requires at most 58 free high coordinates')
    out=[]
    for ci,adj in enumerate(edges):
        for cj in adj:
            begin,end=rb[cj:cj+2]
            if end==begin:
                continue
            for j in range(lb[ci],lb[ci+1],1<<14):
                i_end=min(lb[ci+1],j+(1<<14))
                query=ls[j:i_end]
                lower=np.searchsorted(rs[begin:end],query)+begin
                upper=np.searchsorted(rs[begin:end],query,side='right')+begin
                tally=upper-lower
                cum=np.cumsum(tally)
                if len(cum)==0:
                    continue
                for offset in range(0,int(cum[-1]),1<<16):
                    ids=np.arange(offset,min(cum[-1],offset+(1<<16)))
                    ii=np.searchsorted(cum,ids,side='right')
                    jj=lower[ii]+ids-(cum[ii]-tally[ii])
                    ii+=j
                    for sol in reducer.lifts(0):
                        coeff=lc[ii]^rc[jj]^U(sol)
                        xl=lx[ii]^vmul(coeff,expand[0])
                        xh=rx[jj]^vmul(coeff,expand[1])
                        counts[3]+=len(xl)
                        u=vinv(xl,n,k1,k2)
                        hh,yy=forward(u+U(g),n,k1,k2)
                        ok=hh==xh
                        if mode!='coarse':
                            ok &= ~bad(u)
                        else:
                            _,yl=forward(u,n,k1,k2)
                            ok &= ((yy-yl)&U((1<<r)-1))==U(arg)
                        out.extend(map(int,u[ok]))
    if mode!='coarse':
        if box==((0,mask),(0,mask)):
            blocks=exceptional()
        else:
            # Exhaust an explicitly small native output section for the exceptional pass.
            def on_section():
                for xl in domain(*box[0]):
                    u=vinv(xl,n,k1,k2)
                    yield u[bad(u)]
            blocks=on_section()
        for u in blocks:
            xl,_=forward(u,n,k1,k2)
            xh,_=forward(u+U(g),n,k1,k2)
            ok=((xh&U(mask^box[1][1]))==U(box[1][0])) & ((vmul(xl,ltab)^vmul(xh,rtab))==U(target))
            counts[4]+=len(u)
            out.extend(map(int,u[ok]))
    return out
