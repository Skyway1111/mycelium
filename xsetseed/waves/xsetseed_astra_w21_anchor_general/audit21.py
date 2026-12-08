"""Structural tests independent of the physical target checks."""
from random import Random
from prior import band, Elim, saddle_dimension, shifts
from anchors import quadrant_matrix, stride_tags
from digit_spectrum import pieces


def digit_checks():
    rng=Random(831654)
    total=0
    for bits in (1,2,3,4,5,6,8,12):
        Q=1<<bits
        ds=range(Q) if bits<=6 else rng.sample(range(Q),12)
        xs=list(range(Q)) if bits<=6 else rng.sample(range(Q),48)
        for d in ds:
            for ci in (0,1):
                for co in (0,1):
                    cells=[(base,Elim(U),trace) for base,U,trace in pieces(bits,0,bits,d,ci,co)]
                    for x in xs:
                        pair=x|(((x+d+ci)%Q)<<bits)
                        hits=0
                        for base,E,trace in cells:
                            matched=all(((x% (1<<b))+(d% (1<<b))+ci)>>b==c for b,c in trace)
                            if matched and not E.reduce(base^pair)[0]:
                                hits+=1
                        assert hits==int((x+d+ci)//Q==co),(bits,d,ci,co,x)
                        total+=1
    return total


def partial_fixture():
    n,w,g=64,32,9
    V=[0]*w
    top=w-g
    for i in range(5):
        j=top+i
        if i==0:
            V[j],V[i]=(1<<j)|(1<<i),1<<j
        else:
            V[i],V[j]=(1<<i)|(1<<j),1<<i
    left=[i for i,x in enumerate(V) if not x]
    for i,j in zip(left[::2],left[1::2]):
        V[i],V[j]=(1<<i)|(1<<j),1<<i
    R=[(1<<i)|(1<<(w+i)) for i in range(w)]+[(1<<i)|(x<<w) for i,x in enumerate(V)]
    return R


def structural():
    rng=Random(4242)
    checked=0
    for n in (12,16,22,24,64,128):
        w=n//2
        g=max(1,(10*n+32)//64)
        R=quadrant_matrix(n,rng)
        inv=Elim(R)
        ri=[inv.reduce(1<<i)[1] for i in range(n)]
        assert not inv.kernel and not any(x>>(n-g) for A in (R,ri) for x in A[-g:])
        L=[1<<i for i in range(n)]
        assert all(len(Elim(L[i:i+w]+R[i:i+w]).order)==n for i in range(w+1))
        assert len(Elim(L[w:]+R[w:]).order)==n
        checked+=w+1
    n,w,g,h=64,32,9,4
    R=partial_fixture()
    inv=Elim(R)
    for A in (R,[inv.reduce(1<<i)[1] for i in range(n)]):
        assert len(Elim([x&band(n-g,n-h) for x in A[-g:]]).order)==1
    assert all(len(Elim([(x>>s)% (1<<w) for x in R[j:j+w]]).order)==w for j in (0,w) for s in (0,w))
    ids=[1<<i for i in range(n)]
    for j in range(n):
        W=[(j+i)%n for i in range(w)]
        assert len(Elim([ids[i] for i in W]+[R[i] for i in W]).order)==n
    return checked


def tiny_tags():
    tested=0
    for n in (10,12):
        a,b=shifts(n)
        e=2
        mask=(1<<e)-1
        for G in (0,1,41,(1<<n)-1,0x555% (1<<n)):
            tags=stride_tags(e,a,G)
            for u in range(1<<n):
                y=(u+G)% (1<<n)
                assert (y^(y>>a))&mask in tags[(u^(u>>a))&mask]
                tested+=1
    return tested


def pin_orientations():
    rng=Random(63277)
    checked=0
    for n in [*range(12,25),64,128]:
        N=1<<n
        a,b=shifts(n)
        d=saddle_dimension(n)
        i,s=n-2*a,n-a+d
        m,q=n-s,s-b
        h=a-b
        if m<=h or i+d>q or m>d-i or s-i<q+m:
            continue
        E=band(i,i+d)
        B=(N-1)^E^(E<<a)
        k1=1+(1<<(s-i))
        t0=((1<<m)-1-pow(k1,-1,1<<m))//2
        patterns=range(1<<d) if n<=16 else [0,(1<<d)-1,*[rng.getrandbits(d) for _ in range(12)]]
        for orientation in patterns:
            upper=orientation<<i
            free=(E^upper)|(upper<<a)
            z=(rng.getrandbits(s)&B)|(t0<<s)
            root=z|(rng.getrandbits(n)&((E|(E<<a))^free))
            G=(B-2*z)%N
            raw=[(1<<(i+j))<<(a if orientation>>j&1 else 0) for j in range(m)]
            def values(code):
                u=root
                for j,bit in enumerate(raw):
                    if code>>j&1:
                        u^=bit
                def middle(seed):
                    seed&=N-1
                    return k1*(seed^(seed>>a))%N
                y,Y=middle(u),middle(u+G)
                assert (Y-y)%N==1<<s
                return y>>s,(y>>q)% (1<<m),((Y^(Y>>b))-(y^(y>>b)))%N
            # The input and the top digit differ by a fixed XOR on R followed by
            # an additive offset. A low label which makes its first h bits ones exists.
            pick=next(code for code in range(1<<h) if values(code)[0]%(1<<h)==(1<<h)-1)
            if n<=64:
                words=[values(pick|(t<<h)) for t in range(1<<(m-h))]
            else:
                # Walking the entire cycle is unnecessary: its high endpoints yield
                # one positive and one negative upper XOR difference.
                y0=values(pick)[1]>>h
                loT=(y0<<h)|((1<<h)-1)
                hiT=(((1<<(m-h))-1)^y0)<<h|((1<<h)-1)
                baseT=values(0)[0]
                phys=((root^(root>>a))>>i)% (1<<m)
                offset=(baseT-phys)% (1<<m)
                words=[values(((wanted-offset)% (1<<m))^phys) for wanted in (loT,hiT)]
            assert len({w[1] for w in words})==1
            assert len({w[2] for w in words})>=2
            checked+=1
    return checked


if __name__=='__main__':
    print('physical block and seam assertions',digit_checks())
    print('dense ordinary half-window checks',structural())
    print('64 cyclic half-windows; all four quadrants full; both 5 by 9 partial minors rank 1')
    print('physical two-lane tag checks',tiny_tags())
    print('maximal-prefix alternative pin orientations and bases',pin_orientations())
