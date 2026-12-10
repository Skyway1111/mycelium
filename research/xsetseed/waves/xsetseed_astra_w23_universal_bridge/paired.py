"""Report complete high middle-difference strata and the tuned XOR-pinned child."""
from primitives import band, inverse_mixer, invshift, mix, shifts, translation


def translations(n, k1, k2, stride, m):
    a,b = shifts(n)
    s = n-m
    q = s-b
    assert 0 < m <= min(a,b) and q >= 0
    modulus = 1 << n
    top_mask = (1 << m)-1
    values = set()
    for carry in (0,1):
        top = (k1*((stride >> s)+carry)) & top_mask
        if top == 0:
            values.add(0)
            continue
        step = top & -top
        for digit in range(step-(1 << m), 1 << m, 2*step):
            values.add(k2*((top << s)+(digit << q)) % modulus)
    return sorted(values)


def stratum(n,k1,k2,stride,m,left,right,target,counts,*,r=0,low=0,accept=lambda u: True):
    """Optional absolute left output prefix and seed predicate define a section."""
    a,b = shifts(n)
    s = n-m
    mask = (1 << n)-1
    invert = inverse_mixer(n,k1,k2)
    assert 0 <= r <= s-b and 0 <= low < 1 << r
    for D in translations(n,k1,k2,stride,m):
        for x in translation(n,left,right,target,D,r,n-r,[(low,0)],n,counts):
            u = invert(x)
            if not accept(u):
                continue
            t = (u+stride) & mask
            if ((u^(u>>a))^(t^(t>>a))) & ((1<<s)-1):
                continue
            if (mix(t,n,k1,k2)-x)&mask == D:
                yield u


def chart(n,m,lo,pin=0,top=0,top_mask=None):
    """Free all first-word sites in [lo,n-m) whose inverse chain clears the raw flip mask."""
    a,_ = shifts(n)
    s = n-m
    mask = (1<<n)-1
    assert 0 < m <= a and 0 <= lo <= s and 0 <= top < 1<<m
    P = ((1<<m)-1 if top_mask is None else top_mask) << s
    B = invshift(P,a,n)
    sites = sum(1<<i for i in range(lo,s) if not (invshift(1<<i,a,n)&B))
    assert 0 <= pin < 1<<s and not pin&sites
    v0 = (top<<s)|pin
    base = invshift(v0,a,n)
    stride = (B-2*(base&B))&mask
    return stride,base,B,sites


def unit_child(n,d,pin,k1,k2,left,right,target,counts):
    """One-unit top middle translation, with the actual XOR-carry run and all inverse taps."""
    a,b = shifts(n)
    j = n-a
    s = j+d
    m,q = n-s,s-b
    assert 0 < m and d<=b
    mask = (1<<n)-1
    top = ((1<<m)-1-pow(k1,-1,1<<m))//2
    stride,base,_,sites = chart(n,m,j,pin,top)
    assert sites == band(j,s)
    v0 = base^(base>>a)
    invert = inverse_mixer(n,k1,k2)
    for length in range(1,m+1):
        k = max(0,q+length-j)
        r = j-b+k
        for code in range(1<<k):
            v = v0 | (code << j)
            y = k1*v & mask
            x0 = k2*(y^(y>>b)) % (1<<r)
            for theta in ([(1<<(length-1))-1] + ([(1<<length)-1] if length==m else [])):
                digit = ((y>>q)^theta) % (1<<length)
                D = k2*((1<<s)+(((1<<length)-1-2*digit)<<q))&mask
                for x in translation(n,left,right,target,D,r,n-r,[(x0,0)],n,counts):
                    u = invert(x)
                    actual = u^(u>>a)
                    if (actual^v0)&~sites or (actual>>j)%(1<<k)!=code:
                        continue
                    yl = k1*actual&mask
                    if (yl>>s)%(1<<length)!=theta or ((yl^((yl+(1<<s))&mask))>>s).bit_length()!=length:
                        continue
                    if (mix(u+stride,n,k1,k2)-x)&mask==D:
                        yield u
