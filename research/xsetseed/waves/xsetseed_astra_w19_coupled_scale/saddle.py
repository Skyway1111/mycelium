"""Two cyclic constraints sharing the same middle output digits on a paired chain."""
from hull import Elim,inverse_mixer,lin,mix,shifts
from chain import increment,instance
from adaptive import gray


def unit_block(n,lo,hi,step):
    both = 1|(1 << n)
    for fixed,x,y,co in increment(hi-lo,step):
        yield (x|(y << n)) << lo,[both << i for i in range(lo+fixed,hi)],co


def high_pieces(n,v,s,H,k,eps):
    """Affine unit runs around a short, potentially dense, exact addition digit."""
    if H <= s:
        for word,dirs,carry in unit_block(n,v,H,eps):
            yield word,dirs,carry+(k << (s-H)),[(0,0,0)]
        return
    length = min((k-1).bit_length(),H-s)
    Q = 1 << length
    for word,dirs,carry in unit_block(n,v,s,eps):
        add = k+carry
        for co in range(add//Q,(Q-1+add)//Q+1):
            opts = [((x|(((x+add) % Q) << n)) << s,0,0)
                    for x in range(max(0,co*Q-add),min(Q,(co+1)*Q-add))]
            if s+length==H:
                yield word,dirs,co,opts
                continue
            bit = int(co==2)
            shared = [(1|(1 << n)) << (s+length)] if bit else []
            for tail,more,c in unit_block(n,s+length+bit,H,co >> bit):
                yield word|tail,dirs+shared+more,c,opts


def two_moduli(n,left,right,target,origin,dirs,named,blocks,low,high,want_low,want_high,counts):
    """Binary quotient times two cyclic groups with one exact digit block on each list."""
    N = 1 << n
    mask = N-1
    lm,hm = (1 << low)-1,(1 << high)-1
    def observe(word):
        return lin(left,word&mask)^lin(right,(word >> n)&mask)
    elim = Elim([observe(v) for v in dirs])
    wanted,baseline = elim.reduce(target^observe(origin))
    def project(word,l,h):
        key,code = elim.reduce(observe(word))
        return word,l,h,key,code
    bits = [project(*row) for row in named]
    heights = [(len(row)-1).bit_length() for row in blocks]
    cut = min(len(bits),max(0,(len(bits)+heights[1]-heights[0])//2))
    def enumerated(items,opts):
        for option in opts:
            word,l,h,key,code = project(*option)
            yield word,l&lm,h&hm,key,code
            selected = 0
            for count in range(1,1 << len(items)):
                toggle = count&-count
                x,p,q,k,c = items[toggle.bit_length()-1]
                selected ^= toggle
                sign = 1 if selected&toggle else -1
                l,h = (l+sign*p)&lm,(h+sign*q)&hm
                word,key,code = word^x,key^k,code^c
                yield word,l,h,key,code
    index = {}
    for word,l,h,key,code in enumerated(bits[:cut],blocks[0]):
        index.setdefault((key^wanted,(want_low-l)&lm,(want_high-h)&hm),[]).append((word,code^baseline))
        counts[1] += 1
    kernel = [lin(dirs,k) for k in elim.kernel]
    for word,l,h,key,code in enumerated(bits[cut:],blocks[1]):
        counts[1] += 1
        for other,lift in index.get((key,l,h),()):
            pair = origin^word^other^lin(dirs,code^lift)
            for _,change in gray(kernel):
                result = pair^change
                counts[2] += 1
                yield result&mask,(result >> n)&mask,result >> (2*n)


def coupled(n,d,p,k1,k2,G,base,free,left,right,target,counts,z=None):
    a,b = shifts(n)
    N = 1 << n
    s = n-a+d
    m = n-s
    q,H = s-b,s-b+p
    t = n-H
    k = k2 % (1 << p)
    height = (k-1).bit_length()
    gap,lead = max(q-p,0),max(p-q,0)
    assert 0 < k and m+height <= min(p,b) and q+m+height<=min(H,s) and H<=n
    inv = pow(k2,-1,N)
    V = k2 >> p
    slope = (V*inv) << lead
    both = 1|N
    if z is None:
        def cost(j):
            names = 2*j+2*min(m+height,j)+max(0,min(j,m)-lead)
            block = min(height,max(0,H-s))
            preprocess = max(names+height+gap+block,2*(height+gap),2*block)
            volume = 2*(m+t+2*height-j-min(j,m))
            return max(preprocess,volume)
        z = min((j for j in range(t+1) if gap+min(j,m)<=q),key=cost)
    assert 0<=z<=t and gap+min(z,m)<=q
    U = pow(k,-1,1 << z) if z else 0
    invert = inverse_mixer(n,k1,k2)
    for length in range(1,m+1):
        v = q+length+height
        mid = v-q
        j = min(z,length)
        fixedwidth = min(z,mid)
        lowwidth = max(0,j-lead)
        # Bits in the two cyclic sums. All other output bits enter only the binary system.
        named = []
        for i in range(fixedwidth):
            lowcoef = (1 << i) if i<j else 0
            coeff = (V*U) << i
            named.extend(((1 << (q+i),lowcoef,coeff),(N << (q+i),lowcoef,-coeff)))
        for i in range(z):
            named.extend(((1 << (H+i),0,-(1 << i)),(N << (H+i),0,1 << i)))
        for i in range(lowwidth):
            named.append((both << (gap+i),-(2*slope << i),0))
        dirs = [both << i for i in range(gap+lowwidth,q)]
        for lo,hi in ((q+fixedwidth,v),(H+z,n)):
            for i in range(lo,hi):
                dirs.extend((1 << i,N << i))
        first = [((prefix|(prefix << n))|(c << (2*n)),-2*(((slope*prefix) >> gap)+c),0)
                 for prefix in range(1 << gap) for c in range(k+1 if gap else k)]
        for eps in (-1,0,1):
            hi_constant = V*((1 << (s-q))+U*(eps << mid))
            for origin,extra,up,second in high_pieces(n,v,s,H,k,eps):
                counts[0] += 1
                for x,y,c in two_moduli(n,left,right,target,origin,dirs+extra,named,
                                        (first,second),j,z,-k,hi_constant+up,counts):
                    u = invert(x)
                    if u & ~free != base or mix(u+G,n,k1,k2)!=y:
                        continue
                    yl = k1*(u^(u >> a)) % N
                    if ((yl^((yl+(1 << s)) % N)) >> s).bit_length()!=length:
                        continue
                    wl = yl^(yl >> b)
                    low = wl % (1 << q)
                    true_c = (k2*low >> q)-((V*low << lead) >> gap)
                    if c!=true_c:
                        continue
                    delta = (1 << length)-1-2*((wl >> q) % (1 << length))
                    xm = (x >> q) % (1 << mid)
                    ym = (y >> q) % (1 << mid)
                    if k*delta == ym-xm+(eps << mid):
                        yield u
