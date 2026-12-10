"""Three-bit translation hulls with an independent raw-list cut on each transcript."""
from functools import lru_cache
from fractions import Fraction
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'xsetseed_astra_w16_carryhulls'))
from solvers import Elim, band, gray, lin, mix, pos, shifts, signed_mask, unmix


@lru_cache(None)
def hull(digit, incoming, outgoing):
    words = [x | (((x + digit + incoming) & 7) << 3) for x in range(8)
             if (x + digit + incoming) >> 3 == outgoing]
    if not words:
        return None
    basis = Elim([v ^ words[0] for v in words[1:]])
    return words[0], tuple(col for col, _ in basis.pivots.values())


@lru_cache(None)
def triples(excess, active, labels):
    """Minimize the cubed time bound with exact rational comparisons."""
    two=Fraction(2)
    def charge(k):
        return max(two**(3*(labels+k)), two**(excess+2*labels)*Fraction(27,32)**k,
                   two**(3*(excess+labels-active))*Fraction(9,4)**(3*k))
    return min(range(active//3+1),key=charge)


def translation(n, left, right, target, difference, start, width, labels, rows, counts, k=None):
    """Report x on disjoint (low, high) exteriors. counts = [leaf systems, posts, lifts]."""
    N = 1 << n
    mask = N - 1
    D = difference & mask
    assert D % (1 << start) == 0
    labels = sorted(set(labels))
    if not labels:
        return
    f = (len(labels)-1).bit_length()
    end = start + width
    first = end if not D else min(end, (D & -D).bit_length()-1)
    active = end-first
    E = width+active-rows
    k = triples(E, active, f) if k is None else k
    assert 0 <= 3*k <= active

    def embed(v, at):
        return ((v & 7) << at) | ((v >> 3) << (n+at))

    def syndrome(v):
        return lin(left, v & mask) ^ lin(right, v >> n)

    def scan_digits(at, size, ci, co):
        base = 1 << size
        add = ((D >> at) & (base-1)) + ci
        for x in range(max(0,co*base-add), min(base,(co+1)*base-add)):
            y = (x+add) & (base-1)
            yield (x | (y << n)) << at

    def leaf(at, ci, base, hdr):
        counts[0] += 1
        adjusted = E-6*k+len(hdr)
        length = max(0, min(end-at, (2*adjusted+f+1)//3))
        l1 = max(0, min(length, (length-f)//2))
        mid, tail = at+l1, at+length
        dirs = list(hdr)
        dirs.extend((1 | N) << i for i in range(start,first))
        dirs.extend((1 | N) << i for i in range(tail,end))
        dirs.extend(1 << (n+i) for i in range(tail+1,end))
        elim = Elim([syndrome(v) for v in dirs])
        for cm in (0,1):
            for ct in (0,1):
                for ce in ((0,1) if end<n and tail<end else (ct,) if end<n else (0,)):
                    prefix = base ^ ((D & band(tail,end)) << n)
                    if tail<end:
                        prefix ^= ct << (n+tail)
                    index = {}
                    for part in scan_digits(at,l1,ci,cm):
                        for low,high in labels:
                            ext = low | (high<<end)
                            hext = low | (((high+(D>>end)+ce)<<end)&mask)
                            word = prefix ^ part ^ ext ^ (hext<<n)
                            key,code=elim.reduce(target ^ syndrome(word))
                            index.setdefault(key,[]).append((word,code))
                            counts[1] += 1
                    if not index:
                        continue
                    for part in scan_digits(mid,length-l1,cm,ct):
                        key,code=elim.reduce(syndrome(part))
                        counts[1] += 1
                        for fixed,other in index.get(key,()):
                            for sel in elim.lifts(code ^ other):
                                pair=fixed ^ part
                                for j in pos(sel):
                                    pair ^= dirs[j]
                                counts[2] += 1
                                x,y=pair&mask,pair>>n
                                if (x+D)&mask != y:
                                    continue
                                # Overflow at the top of a traced digit is invisible in x,y.
                                # The true boundary transcript selects exactly one leaf.
                                if any(((x % (1<<p))+(D % (1<<p))) >> p != c for p,c in boundaries):
                                    continue
                                if any(((x % (1<<p))+(D % (1<<p))) >> p != c
                                       for p,c in ((mid,cm),(tail,ct))):
                                    continue
                                if end<n and ((x % (1<<end))+(D % (1<<end))) >> end != ce:
                                    continue
                                yield x

    boundaries=[]
    def visit(j, ci, base, dirs):
        at=first+3*j
        if j==k:
            yield from leaf(at,ci,base,dirs)
            return
        for co in (0,1):
            piece=hull((D>>at)&7,ci,co)
            if piece is None:
                continue
            origin, basis=piece
            boundaries.append((at+3,co))
            yield from visit(j+1,co,base ^ embed(origin,at),dirs+tuple(embed(v,at) for v in basis))
            boundaries.pop()
    yield from visit(0,0,0,())


def nominal_cube(n,c,z,k1,k2,q,left,right,target,counts,sign=1):
    N=1<<n
    L,h0,U,high=signed_mask(n,c,sign)
    g=((N-1)^U)-2*z
    correction=(k1-sign) % N
    e=n-(correction&-correction).bit_length()+1 if correction else 0
    assert e<=n-shifts(n)[1]-h0
    phase_mask=(U & ((1<<e)-1)) | high
    s=max(e,L)
    mask=band(0,c)|band(s,h0)
    span=q*((1<<(h0-s))-1)
    w=min(n-s,span.bit_length())
    for _,phase in gray([1<<i for i in pos(phase_mask)]):
        base=z|phase
        wl,wh=(mix(base+j,n,k1,1) for j in (0,g))
        bl,bh=wl&~mask,wh&~mask
        D=(k2*(bh-bl)) % N
        labels=[]
        for xi in range(1<<c):
            x0=k2*(bl+xi)%N
            begin=x0>>s
            blocks=({0} if w==n-s else
                    {v % (1<<(n-s-w)) for v in range(begin>>w,((begin+span)>>w)+1)})
            labels.extend((x0% (1<<s),b) for b in blocks)
        for x in translation(n,left,right,target,D,s,w,labels,n,counts):
            u=unmix(x,n,k1,k2)
            if u&~U==z and u&phase_mask==phase and mix(u+g,n,k1,k2)==(x+D)%N:
                yield u


def chain_instance(n,d,k1,k2,base,pins):
    """Free complete length-two shift chains and choose a physical stride."""
    a,b=shifts(n)
    s=n-a+d
    m=n-s
    bottom=n-2*a
    assert 0<d<=a-bottom and m>=1 and s>=n-b
    free=band(bottom,bottom+d)
    upper=free<<a
    B=((1<<n)-1) ^ free ^ upper
    top=((1<<m)-1-pow(k1*k2,-1,1<<m))//2
    z=(base & B & ((1<<s)-1)) | (top<<s)
    return ((B-2*z) % (1<<n), z | (pins&upper), free)


def affine_words(n,left,right,target,base,dirs,counts):
    mask=(1<<n)-1
    def observe(v):
        return lin(left,v&mask)^lin(right,v>>n)
    elim=Elim([observe(v) for v in dirs])
    key,code=elim.reduce(target^observe(base))
    counts[0]+=1
    if key:
        return
    for sel in elim.lifts(code):
        pair=base
        for i in pos(sel):
            pair^=dirs[i]
        counts[2]+=1
        yield pair&mask,pair>>n


def unit_add_regions(bits,step):
    """Disjoint affine graph of z -> z+step modulo 2^bits, step in {-1,0,1}."""
    if not step:
        yield 0,0,0
        return
    for j in range(bits+1):
        length=min(bits,j+1)
        x=(1<<j)-1 if step==1 else (0 if j==bits else 1<<j)
        yield length,x,(x+step)% (1<<length)


def chain_cube(n,d,k1,k2,height,g,base,free,left,right,target,counts):
    a,b=shifts(n)
    s=n-a+d
    m=n-s
    start=s-b
    stop=start+m+height
    assert stop<=s and abs(((k2+(1<<(n-start-1)))%(1<<(n-start)))-(1<<(n-start-1))) <= 1<<height
    N=1<<n
    both=1|N
    common=[both<<i for i in range(start)]
    middle=[1<<i for i in range(start,stop)]+[N<<i for i in range(start,stop)]
    # Carry out of the unknown signed displacement is -1, 0, or +1.
    # At bit s the constant +1 remains, together with that carry's propagation.
    for eps in (-1,0,1):
        for fix,x,y in unit_add_regions(s-stop,eps):
            co=(x+eps)//(1<<(s-stop)) if fix==s-stop else 0
            high_add=1+co
            # high_add is 0,1 or 2; for 2 the low high-digit bit is shared.
            common_bit=int(high_add==2)
            for f2,x2,y2 in unit_add_regions(n-s-common_bit, high_add>>common_bit):
                origin=((x | (y<<n))<<stop) | ((x2 | (y2<<n))<<(s+common_bit))
                dirs=common+middle+[both<<i for i in range(stop+fix,s)]
                dirs += [both<<i for i in range(s,s+common_bit)]
                dirs += [both<<i for i in range(s+common_bit+f2,n)]
                for xl,xh in affine_words(n,left,right,target,origin,dirs,counts):
                    u=unmix(xl,n,k1,k2)
                    if u&~free!=base or mix(u+g,n,k1,k2)!=xh:
                        continue
                    # Different eps only name the same pair when their high carry vanishes modulo the word.
                    if ((xh>>stop)-(xl>>stop)-(1<<(s-stop))) % (1<<(n-stop)) != eps % (1<<(n-stop)):
                        continue
                    yield u


def folded_columns(n,k2,left,right,target):
    _,b=shifts(n)
    N=1<<n
    linear_k=k2 if k2 in (1,1+(N>>1)) else 1
    correction=(k2-linear_k)%N
    low=n if not correction else (correction&-correction).bit_length()-1
    quotient=Elim(left[low:]+right[low:])
    def columns(cols):
        return [quotient.reduce(lin(cols,(((1<<i)^((1<<i)>>b))*linear_k)%(1<<n)))[0]
                for i in range(n)]
    l,h=columns(left),columns(right)
    return l,h,quotient.reduce(target)[0]^lin(h,N-1),n-len(quotient.order)


def folded_cube(n,d,p,k1,k2,left,right,target,counts,base=0):
    """A short low multiplier on the reflected low cube. High multiplier digits are free."""
    a,_=shifts(n)
    N=1<<n
    word=N-1
    inv1=pow(k1,-1,N)
    actual_target=target
    g=(N-(1<<d)-2*base)%N
    vb=base^(base>>a)
    assert not (base & ((1<<d)-1)) and vb % (1<<p)==0
    q=k1% (1<<p)
    lo=min(p,(q*((1<<d)-1)).bit_length())
    assert q*((1<<d)-1)<1<<p
    gap=p-lo
    compressed=n-gap
    vh0=(base+g)%N
    C=vb+(vh0 ^ (vh0>>a))
    D=(-1-k1*C)&word
    l,h,target,rows=folded_columns(n,k2,left,right,target)
    lc=l[:lo]+l[p:]
    hc=h[:lo]+h[p:]
    for carry in (0,1) if lo else (0,):
        middle=((D>>lo)% (1<<gap))+carry
        gapword=middle % (1<<gap)
        dpack=((D% (1<<lo))+(((D>>p)+(middle>>gap)-carry)<<lo))% (1<<compressed)
        subtarget=target ^ lin(h,gapword<<lo)
        for z in translation(compressed,lc,hc,subtarget,dpack,0,compressed,[(0,0)],rows,counts):
            if ((z% (1<<lo))+(D% (1<<lo)))>>lo!=carry:
                continue
            y=(z% (1<<lo)) | ((z>>lo)<<p)
            rel=inv1*y % N-vb
            if 0<=rel<1<<d:
                u=base|rel
                if lin(left,mix(u,n,k1,k2))^lin(right,mix(u+g,n,k1,k2))==actual_target:
                    yield u


def nominal_fold(n,k1,k2,g,base,free,p,left,right,target,counts):
    """Low affine raw digits and a compact middle-word reflection."""
    a,_=shifts(n)
    N=1<<n
    low=(1<<p)-1
    assert k1 % (1<<p)==1
    rawbits=list(pos(free))
    d=len(rawbits)
    e=n-p
    v0=base^(base>>a)
    high_seed=(base+g)%N
    v1=high_seed^(high_seed>>a)
    vdirs=[(1<<i)^((1<<i)>>a) for i in rawbits]
    assert all(v & ~(v0^v1)==0 for v in vdirs)
    D=(-1-k1*(v0+v1))%N
    l,h,t,rows=folded_columns(n,k2,left,right,target)
    t ^= lin(l,v0&low)^lin(h,(~v1)&low)
    lc=[lin(l,v&low)^lin(h,v&low) for v in vdirs]+l[p:]
    hc=[0]*d+h[p:]
    for carry in (0,1):
        delta=(((D>>p)+carry)<<d) % (1<<(d+e))
        for word in translation(d+e,lc,hc,t,delta,0,d+e,[(0,0)],rows,counts):
            u=base
            for j in pos(word&((1<<d)-1)):
                u ^= 1<<rawbits[j]
            y=k1*(u^(u>>a))%N
            if y>>p!=word>>d or ((y&low)+(D&low))>>p!=carry:
                continue
            if lin(left,mix(u,n,k1,k2))^lin(right,mix(u+g,n,k1,k2))==target:
                yield u
