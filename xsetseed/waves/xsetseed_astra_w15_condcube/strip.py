"""A partial-carry solver on a coupled modular strip, with direct forward oracles."""
import argparse
import math
import random
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent


def inverse_shift(x, k, n):
    while k < n:
        x ^= x >> k
        k *= 2
    return x


def image(x, cols):
    result = 0
    while x:
        bit = x & -x
        result ^= cols[bit.bit_length()-1]
        x ^= bit
    return result


def solutions(cols, rhs):
    """Stream all coefficient masks solving a binary column equation."""
    pivots = {}
    kernel = []
    for i, col in enumerate(cols):
        code = 1 << i
        while col:
            j = col.bit_length()-1
            if j not in pivots:
                pivots[j] = col, code
                break
            v, k = pivots[j]
            col ^= v
            code ^= k
        else:
            kernel.append(code)
    particular = 0
    while rhs:
        j = rhs.bit_length()-1
        if j not in pivots:
            return
        v, k = pivots[j]
        rhs ^= v
        particular ^= k
    yield particular
    for i in range(1, 1 << len(kernel)):
        particular ^= kernel[(i & -i).bit_length()-1]
        yield particular


def digit_traces(digit, length):
    """Affine hulls of the two-bit carry transitions, with their exact outputs."""
    stack=[(0,0,0,0,0,0)]
    while stack:
        i,cin,x,y,free,shear=stack.pop()
        if i==length:
            yield cin,x,y,free,shear
            continue
        total=((digit>>i)&3)+cin
        for cout,lo,hi in [(0,0,4-total),(1,4-total,4)]:
            size=hi-lo
            if not size:
                continue
            local=3 if size>=3 else size-1
            z=lo & ~local
            stack.append((i+2,cout,x|(z<<i),y|(((z+total)&3)<<i),
                          free|(local<<i),shear|((total&1)<<i)))


def strip(n, left, right, target, delta, start, width, base, counts):
    """Enumerate exact x in the aligned left box with observation (x,x+delta)."""
    mask = (1 << n)-1
    j = min(width, (delta & -delta).bit_length()-1-start if delta else width)
    if j < 0 or base & (((1 << width)-1) << start):
        raise ValueError('fixed low bits or aligned interval')
    m = width-j
    rank = max((x.bit_length() for x in (*left,*right)),default=0)
    beta = math.log2(2+2*math.sqrt(2))/2-1
    lam = 2*max(0,min(m//2,round((width+m-rank)/(3-2*beta))))
    first, end = start+j, start+width
    upper = delta >> first
    ext = mask ^ ((1 << end)-1)
    high = (base + ((delta >> end) << end)) & ext
    high_flip = high ^ ((high+(1 << end)) & mask)
    for cin, fixed, paired, free, shears in digit_traces(upper,lam):
        counts[0] += 1
        free_raw = (((1 << j)-1)<<start) | (free<<first) | (((1 << (m-lam))-1)<<(first+lam))
        xp = base | (fixed << first)
        yp = (base & ~ext) | (paired << first) | high
        # The untraced bits use x_i xor D_i xor c_i, including the known c_lam.
        if lam<m:
            yp ^= (upper & (((1 << m)-1) ^ ((1 << lam)-1))) << first
            yp ^= cin << (first+lam)
        elif cin:
            yp ^= high_flip
        shears <<= first
        direction = [(1<<i, (1<<i) | (((shears>>i)&1)<<(i+1)))
                     for i in range(start,end) if free_raw>>i&1]
        for c in range(lam+1,m+1-int(end==n)):
            direction.append((0, (1 << (first+c)) if c<m else high_flip))
        cols = [image(x,left)^image(y,right) for x,y in direction]
        rhs = target ^ image(xp,left) ^ image(yp,right)
        for selected in solutions(cols,rhs):
            counts[1] += 1
            x,y = xp,yp
            while selected:
                bit = selected & -selected
                dx,dy = direction[bit.bit_length()-1]
                x ^= dx
                y ^= dy
                selected ^= bit
            checkpoint=(1 << lam)-1
            real_carry=(((x>>first)&checkpoint)+(upper&checkpoint))>>lam
            if real_carry==cin and (x+delta)&mask == y:
                yield x


def mix(u,n,k1,k2):
    mask=(1 << n)-1
    a,b=(30*n+32)//64,(27*n+32)//64
    z=u & mask
    y=(k1*(z^(z>>a)))&mask
    return (k2*(y^(y>>b)))&mask


def inv(x,n,k1,k2):
    N=1 << n
    a,b=(30*n+32)//64,(27*n+32)//64
    y=inverse_shift((pow(k2,-1,N)*x) & (N-1),b,n)
    return inverse_shift((pow(k1,-1,N)*y) & (N-1),a,n)


def band(i,j):
    return (1 << j)-(1 << i)


def description(n,wide=False):
    a,b=(30*n+32)//64,(27*n+32)//64
    start=n-a-b
    rho=(1-1/(2*2**(113/128)-1))/2
    c=a-b if wide else max(0,round((rho*n-b+start)/2))
    U=band(0,c)|band(start,b+c)
    G=((1 << n)-1)^U
    C=mix(G,n,1,1)
    assert C % (1 << (b+c))==0
    return start,b+c,c,U,G,C


def coupled_seeds(n,k1,k2,short,left,right,target,counts,wide=False,keep=None):
    s,end,c,U,g,_=description(n,wide)
    k=end-s if keep is None else min(end-s,keep)
    U &= band(0,c)|band(s,s+k)
    N=1 << n
    if (k2-short) % (1 << (n-s)):
        raise ValueError('the lifted short multiplier must be exact on varying digits')
    if short<=0:
        raise ValueError('short representative must be positive')
    width=min(n-s,(short*((1 << k)-1)).bit_length())
    correction=(k1-1)%N
    e=n-(correction&-correction).bit_length()+1 if correction else 0
    b=(27*n+32)//64
    if e>c or n-e-b<end:
        raise ValueError('phase width falls outside this cube certificate')
    for phase in range(1 << e):
        nominal=phase^(phase>>b)
        offsets=[(mix(phase+vv,n,k1,1)-nominal)%N for vv in (0,g)]
        assert all(z%(1<<end)==0 for z in offsets)
        D=k2*(offsets[1]-offsets[0])%N
        for xi in range(1 << c):
            x0=k2*(xi+offsets[0])%N
            lower=x0 >> s
            upper=lower+short*((1 << k)-1)
            blocks={0} if width==n-s else {lo % (1 << (n-s-width)) for lo in range(lower >> width,(upper >> width)+1)}
            for label in blocks:
                base=(label<<(s+width)) | (x0% (1 << s))
                for x in strip(n,left,right,target,D,s,width,base,counts):
                    u=inv(x,n,k1,k2)
                    if u & ~U or u% (1<<e)!=phase or (u^(u>>b))% (1<<c)!=xi:
                        continue
                    if image(mix(u,n,k1,k2),left)^image(mix(u+g,n,k1,k2),right)==target:
                        yield u


def coupled(n,k1,k2,short,left,right,target,wide=False,keep=None):
    counts=[0,0]
    hits=sorted(coupled_seeds(n,k1,k2,short,left,right,target,counts,wide,keep))
    assert len(hits)==len(set(hits))
    return hits,counts


def matrix(n,r,rnd,mode):
    mask=(1 << r)-1
    if mode=='split':
        full=[1<<i for i in range(n)]
        return ([full[i]&mask if i%2 else 0 for i in range(n)],
                [full[i]&mask if i%2==0 else 0 for i in range(n)])
    cols=[1<<i for i in range(n)]
    for _ in range(7*n):
        i,j=rnd.sample(range(n),2)
        cols[i]^=cols[j]
    left=[x&mask for x in cols]
    if mode=='equal':
        return left,left
    rnd.shuffle(cols)
    for _ in range(7*n):
        i,j=rnd.sample(range(n),2)
        cols[i]^=cols[j]
    return left,[x&mask for x in cols]


def linear_array(x,cols):
    result=np.zeros_like(x)
    for j in range(0,len(cols),8):
        table=[0]*256
        for t in range(1,256):
            b=t&-t; i=j+b.bit_length()-1
            table[t]=table[t^b]^(cols[i] if i<len(cols) else 0)
        result^=np.array(table,dtype=np.uint64)[(x>>j)&255]
    return result


def audit(n):
    rnd=random.Random(153100+n)
    N=1 << n
    for family in ['short','upper','full','project','perturb','diff']:
        wide=family in ('project','perturb')
        s,end,c,U,g,C=description(n,wide)
        keep=min(12,end-s) if n==64 and wide else None
        usable=U if keep is None else U & (band(0,c)|band(s,s+keep))
        h={'short':n//2,'upper':n//2,'full':n,'project':max(1,n//9),'perturb':n,'diff':n}[family]
        q=(1 << (h-1))|rnd.getrandbits(h)|1
        k2=q | (rnd.getrandbits(s) << (n-s)) if family=='upper' else q
        k1=rnd.getrandbits(n)|1 if family=='diff' else 1
        if family=='perturb' and c:
            e=min(c,2)
            k1|=(rnd.getrandbits(e)|1)<<(n-e)
        r=n if family!='project' else min(n,12 if n==64 else max(3,n//4))
        mode='split' if family=='upper' else 'equal' if family=='project' and n!=64 else 'dense'
        ml,mh=matrix(n,r,rnd,mode)
        planted=rnd.getrandbits(n)&usable
        if family=='diff':
            g=rnd.getrandbits(n)
            planted=rnd.getrandbits(n)
        witness=mix(planted,n,k1,k2)
        delta=(mix(planted+g,n,k1,k2)-witness)%N
        targets={image(witness,ml)^image(mix(planted+g,n,k1,k2),mh),rnd.getrandbits(r)}
        if family=='project':
            targets.add(0)
        width=min(16,n) if n==64 and family=='diff' else n
        box=witness & ~((1 << width)-1)
        def direct_arrays():
            if family=='diff' and n<64:
                for start in range(0,N,1 << 18):
                    u=np.arange(start,min(N,start+(1 << 18)),dtype=np.uint64)
                    x=mix(u,n,k1,k2)
                    y=mix(u+g,n,k1,k2)
                    sel=(y-x)&(N-1)==delta
                    yield len(u),u[sel],x[sel],y[sel]
            elif family=='diff':
                x=np.arange(1 << width,dtype=np.uint64) | np.uint64(box)
                # Independent inverse from the RIGHT side, final forward check on the left.
                y=(x+delta)&(N-1)
                u=(inv(y,n,k1,k2)-g)&(N-1)
                select=mix(u,n,k1,k2)==x
                yield len(x),u[select],x[select],y[select]
            else:
                bits=[i for i in range(n) if usable>>i&1]
                for start in range(0,1 << len(bits),1 << 18):
                    z=np.arange(start,min(1 << len(bits),start+(1 << 18)),dtype=np.uint64)
                    u=np.zeros_like(z)
                    for i,b in enumerate(bits):
                        u |= ((z>>i)&1)<<b
                    x,y=mix(u,n,k1,k2),mix(u+g,n,k1,k2)
                    if k1==1:
                        assert np.all((y-x)&(N-1)==k2*C%N)
                    yield len(u),u,x,y
        oracle={t:[] for t in targets}
        visited=0
        for pop,u,x,y in direct_arrays():
            visited+=pop
            syn=linear_array(x,ml)^linear_array(y,mh)
            for t in targets:
                oracle[t]+=u[syn==t].tolist()
        for t in sorted(targets):
            if family=='diff':
                counts=[0,0]
                hits=[]
                for x in strip(n,ml,mh,t,delta,0,width,box,counts):
                    u=inv(x,n,k1,k2)
                    if mix(u+g,n,k1,k2)==(x+delta)%N:
                        hits.append(u)
                hits.sort()
            else:
                hits,counts=coupled(n,k1,k2,q,ml,mh,t,wide,keep)
            assert hits==sorted(oracle[t]),(n,family,t,len(hits),len(oracle[t]))
            yield [n,family,r,t,visited,*counts,len(hits)]


def read_columns(lines,n):
    rows=[tuple(int(z,0) for z in line.split()) for line in lines if line.strip()]
    if not 1<=len(rows)<=n or not all(len(x)==2 and all(0<=v<(1<<n) for v in x) for x in rows):
        raise ValueError('stdin requires 1 through n pairs of n-bit row masks')
    cols=[[sum(((row[i]>>j)&1)<<k for k,row in enumerate(rows)) for j in range(n)] for i in (0,1)]
    return cols,len(rows)


def solve_cli(args):
    ap=argparse.ArgumentParser(description='Exact seed stream on a supplied coupled chart')
    ap.add_argument('family',choices=['saddle','wide','fixed'])
    for key in ['n','K1','K2','G','target']: ap.add_argument(key,type=lambda z:int(z,0))
    ap.add_argument('--difference',type=lambda z:int(z,0))
    a=ap.parse_args(args)
    n=a.n
    N=1<<n
    if n<12 or not (0<a.K1<N and a.K1&1 and 0<a.K2<N and a.K2&1 and 0<=a.G<N):
        ap.error('require n>=12, odd n-bit multipliers and n-bit stride')
    cols,r=read_columns(sys.stdin,n)
    if a.target<0 or a.target>=1<<r:
        ap.error('target does not fit the supplied rows')
    if a.family=='fixed':
        if a.difference is None: ap.error('fixed needs --difference D')
        delta=a.difference%N
        for x in strip(n,*cols,a.target,delta,0,n,0,[0,0]):
            u=inv(x,n,a.K1,a.K2)
            if mix(u+a.G,n,a.K1,a.K2)==(x+delta)%N:
                print(u)
    else:
        wide=a.family=='wide'
        start,_,_,_,g,_=description(n,wide)
        if a.G!=g: ap.error('stride differs from the requested physical cube')
        short=a.K2% (1<<(n-start))
        for u in coupled_seeds(n,a.K1,a.K2,short,*cols,a.target,[0,0],wide):
            print(u)


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='solve':
        solve_cli(sys.argv[2:])
        sys.exit()
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('n',nargs='*',type=int)
    args=ap.parse_args()
    print('n,family,rows,target,oracle_domain,trace_systems,linear_solutions,hits',flush=True)
    for n in args.n or [*range(12,25),64]:
        for row in audit(n):
            print(*row,sep=',',flush=True)
