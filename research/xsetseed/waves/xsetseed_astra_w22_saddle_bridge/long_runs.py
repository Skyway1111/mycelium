"""Choose and report a complete paired child using modular interval counts."""
from shared import band, inverse_mixer, lin, mix, shifts
from prior import invshift
from common import translation
from saddle import high_pieces
import paired20


def floors(n, m, a, b):
    """Sum floor((a*x+b)/m) for 0 <= x < n, including signed offsets."""
    ans=0
    while True:
        q,a=divmod(a,m)
        ans+=q*(n*(n-1)//2)
        q,b=divmod(b,m)
        ans+=q*n
        y=a*n+b
        if y<m:
            return ans
        n,b=divmod(y,m)
        m,a=a,m


def count(lo,hi,step,offset,mod,u,v):
    n=hi-lo
    b=offset+lo*step
    return floors(n,mod,step,b-u)-floors(n,mod,step,b-v)


def points(lo,hi,measure):
    """Enumerate only nonempty nodes. The unit is a seed or a quotient bucket."""
    if lo>=hi or not measure(lo,hi):
        return
    if hi==lo+1:
        yield lo
    else:
        mid=(lo+hi)//2
        yield from points(lo,mid,measure)
        yield from points(mid,hi,measure)


def strategy(n,d,k1,ell,mode='auto'):
    a,b=shifts(n)
    i,s=n-2*a,n-a+d
    m,q=n-s,s-b
    assert 0<=ell<m and q>=i
    I,H=1<<(s-i),1<<d
    Q=I<<ell
    t0=((1<<m)-1-pow(k1,-1,1<<m))//2
    off=k1*t0*I
    def mass(x,y):
        return count(x,y,k1,off,Q,Q-I,Q)
    total=mass(0,I)
    if mode=='auto':
        mode='list' if total*(1<<ell)<=64*I else 'buckets'
    if mode=='list':
        lo,hi=0,I
        while hi-lo>H:
            mid=(lo+hi)//2
            if 2*mass(lo,mid)<=mass(lo,hi):
                hi=mid
            else:
                lo=mid
        B=lo
    else:
        B=0
        for j in range(min(16,I//H)):
            lo=j*(I//min(16,I//H))
            if not mass(lo,lo+I//min(16,I//H)):
                B=lo
                break
    raw=band(i,i+d)
    masked=((1<<n)-1)^raw^(raw<<a)
    base=invshift((t0<<s)|(B<<i),a,n) & ~raw
    G=(masked-2*(base&masked))% (1<<n)
    length=1<<(q-i)
    def occupied():
        return points((Q-I)//length,Q//length,lambda u,v:
                      count(B,B+H,k1,off,Q,u*length,v*length))
    def seeds():
        origin=(base^(base>>a))>>i
        for x in points(B,B+H,mass):
            yield base|(((origin^x)&(H-1))<<i)
    return G,base,raw,mode,seeds,occupied


def known(n,d,k1,k2,G,base,free,L,theta,W,p,left,right,target,counts):
    """Separate the signed middle carry from the high multiplier contribution."""
    a,b=shifts(n)
    N=1<<n
    s=n-a+d
    q=s-b
    H0=q+p
    assert q+L<=H0<=s
    delta=(1<<L)-1-2*W
    D=k2*((1<<s)+(delta<<q))&(N-1)
    inv=inverse_mixer(n,k1,k2)
    # On the intervening band x_R-x_L is just the middle carry (possibly -1).
    # high_pieces also returns the correct jump at H0.
    for eps in (-1,0,1):
        for origin,dirs,up,opts in high_pieces(n,q+L,s,H0,1,eps):
            assert len(opts)==1 and opts[0][0]==0
            mask=N-1
            orig=lin(left,origin&mask)^lin(right,origin>>n)
            shared=[lin(left,z&mask)^lin(right,z>>n) for z in dirs]
            # Strip the middle carry and restore it as the seam into the high digit.
            # Include common low q + all independent signed-carry piece directions.
            shared += [left[j]^right[j] for j in range(q)]
            off=len(shared)
            ml=shared+left[q:q+L]+left[H0:]
            mr=[0]*off+right[q:q+L]+right[H0:]
            # The carry out of the low L bits of delta is measured for delta mod 2^L.
            # eps = (delta-(X_H-X_L))/2^L; that carry is eps-floor(delta/2^L).
            carry=eps-(delta>>L)
            if carry not in (0,1):
                continue
            jump=up+(k2>>p)*((1<<(s-q))+delta)
            step=((delta%(1<<L))+((jump-carry)<<L))<<off
            for word in translation(len(ml),ml,mr,target^orig,step,0,len(ml),[(0,0)],n,counts):
                coef=word% (1<<off)
                pair=origin
                for j,z in enumerate(dirs):
                    if coef>>j&1:
                        pair^=z
                low=coef>>len(dirs)
                mid=(word>>off)% (1<<L)
                high=word>>(off+L)
                if (mid+(delta%(1<<L)))>>L!=carry:
                    continue
                x=(pair&mask)|low|(mid<<q)|(high<<H0)
                u=inv(x)
                if u&~free!=base:
                    continue
                yl=k1*(u^(u>>a))&mask
                if (yl>>s)% (1<<L)!=theta or (((yl^((yl+(1<<s))&mask))>>s).bit_length()!=L):
                    continue
                wl=yl^(yl>>b)
                if (wl>>q)% (1<<L)!=W or (mix(u+G,n,k1,k2)-x)&mask!=D:
                    continue
                yield u


def report(n,d,k1,k2,p,ell,left,right,target,plan,counts):
    G,base,raw,mode,seeds,buckets=plan
    a,b=shifts(n)
    s=n-a+d
    m=n-s
    # Short runs use the checked three-key implementation with an actual loop cutoff.
    yield from short(n,d,p,k1,k2,G,base,raw,left,right,target,counts,ell)
    if mode=='list':
        for u in seeds():
            counts[2]+=1
            if lin(left,mix(u,n,k1,k2))^lin(right,mix(u+G,n,k1,k2))==target:
                yield u
        return
    ys=list(buckets())
    for L in range(ell+1,m+1):
        tops=[(1<<(L-1))-1]
        if L==m:
            tops.append((1<<L)-1)
        for theta in tops:
            for W in sorted({(y^theta)% (1<<L) for y in ys}):
                yield from known(n,d,k1,k2,G,base,raw,L,theta,W,p,left,right,target,counts)


def short(n,d,p,k1,k2,G,base,raw,left,right,target,counts,ell):
    # The original reporter exposes no run cutoff. Specialize only its outer
    # iterator; all arithmetic, joins, and physical checks are the upstream code.
    from inspect import getsource
    source=paired20.report
    old='for L in range(1,m+1):'
    body=getsource(source)
    assert body.count(old)==1
    env=dict(source.__globals__, run_lengths=range(1,ell+1))
    exec(compile(body.replace(old,'for L in run_lengths:'),source.__code__.co_filename,'exec'),env)
    yield from env['report'](n,d,p,k1,k2,G,base,raw,left,right,target,counts)
