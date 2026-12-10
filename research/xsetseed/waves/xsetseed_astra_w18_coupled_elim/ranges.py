"""Report one cyclic range of possible output differences, including short pre-final progressions."""
import argparse
from random import Random
from adaptive import inverse_mixer, Elim, gray, lin, mix, translation, unmix
from audit import U64, domain, forward, matrix, table, vinv, vmul


def range_seeds(n,k1,k2,G,left,right,target,start,length,counts,box=None,pre=False):
    N=1 << n; mask=N-1
    assert 1<=length<=N
    if pre:
        raw_start,raw_width=start,length
        start=k2*start % N
        length=min(N,1+k2*(length-1))
    invert=inverse_mixer(n,k1,k2)
    inv2=pow(k2,-1,N)
    start &= mask
    h=(length-1).bit_length();p=n-h;low=(1 << h)-1
    exterior,width=(0,n) if box is None else box
    assert 0<=width<=n and exterior % (1 << width)==0
    # A box cut inside the low digit also works by fixing its extra left coordinates.
    left_free=min(h,width)
    low_cols=left[:left_free]+right[:h]
    low_dirs=[1 << i for i in range(left_free)]+[1 << (n+i) for i in range(h)]
    fixed=exterior & low
    rhs=target ^ lin(left,fixed)
    elim=Elim(low_cols)
    ql=[elim.reduce(v)[0] for v in left[h:]]
    qr=[elim.reduce(v)[0] for v in right[h:]]
    qt=elim.reduce(rhs)[0]
    hiwidth=max(0,width-h)
    diffs=sorted({((start >> h)+c) % (1 << p) for c in (0,1,2)})
    kernel=[lin(low_dirs,k) for k in elim.kernel]
    for D in diffs:
        for x in translation(p,ql,qr,qt,D,0,hiwidth,[(0,exterior >> (h+hiwidth))],n-len(elim.order),counts):
            y=(x+D) % (1 << p)
            v,code=elim.reduce(rhs ^ lin(left[h:],x)^lin(right[h:],y))
            assert not v
            initial=fixed | (x << h) | (y << (n+h))
            initial ^= lin(low_dirs,code)
            for _,k in gray(kernel):
                pair=initial ^ k;xl=pair&mask;xh=pair >> n
                counts[3]+=1
                if (xh-xl-start)&mask >= length:
                    continue
                if pre and ((inv2*(xh-xl)-raw_start)&mask)>=raw_width:
                    continue
                u=invert(xl)
                if mix(u+G,n,k1,k2)==xh:
                    yield u


def test(n):
    R=Random(0x18C222+n);N=1 << n;mask=N-1
    for case in range(3):
        left,right=matrix(n,R,'split' if case==1 else 'full')
        k1=R.getrandbits(n)|1
        k2=(R.getrandbits(max(2,round(n/8)))|1) if case==2 else R.getrandbits(n)|1
        width=n if n<64 else 17
        xl=R.getrandbits(n);G=R.getrandbits(n)
        u=unmix(xl,n,k1,k2);xh=mix(u+G,n,k1,k2)
        size=(1 << (max(3,n//3) if n<64 else 5))-3
        if case==0:size=3
        delta=((xh-xl)*(pow(k2,-1,N) if case==2 else 1))&mask
        start=(delta-R.randrange(size))&mask
        if case==1 and n%2:start=mask-1
        target=lin(left,xl)^lin(right,xh)
        base=xl&~((1 << width)-1)
        lt,rt=table(left),table(right)
        ref=[]
        for words in domain(base,(1 << width)-1):
            seeds=words if n<64 else vinv(words,n,k1,k2)
            x,_=forward(seeds,n,k1,k2);y,_=forward(seeds+U64(G),n,k1,k2)
            delta=(y-x)*U64(pow(k2,-1,N) if case==2 else 1)
            hit=(((delta-U64(start))&U64(mask))<U64(size))&((vmul(x,lt)^vmul(y,rt))==U64(target))
            ref.extend(map(int,seeds[hit]))
        counts=[0]*4
        ans=sorted(range_seeds(n,k1,k2,G,left,right,target,start,size,counts,(base,width),case==2))
        assert ans==sorted(ref),(case,n,ref[:3],ans[:3])
        print(n,case,1 << width,*counts,len(ref),sep=',',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('widths',nargs='*',type=int)
    for n in ap.parse_args().widths or [*range(12,25),64]:test(n)
