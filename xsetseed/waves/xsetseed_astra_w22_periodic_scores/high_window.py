"""Two-choice higher digits for a growing, unrestricted high multiplier word."""
from itertools import product
from random import Random
from planner import shifts
from geometry import grid


def options(v,w,Lstar,G,a,h,c,unchanged):
    mask=(1<<c)-1;flips=v^w;assert (flips>>h)&mask==mask
    o=a if unchanged=='bottom' else 0;B=((G>>(o+h+1))^(flips>>(h+1)))&mask
    Y=B if unchanged=='bottom' else B^(v>>h&mask);Yp=Y^mask if unchanged=='bottom' else Y
    return {Yp^(((Lstar^Y)+(G>>(2*a+h))+e)&mask) for e in (0,1)}


def read_segment(y,low,k,c,j,J):
    # y can contain arbitrary placeholders below j outside the known low digit.
    w=k+c-j;return (((y>>j)-J*low)&((1<<w)-1))>>(k-j)


def encoded_options(yL,yRbelow,v0,w0,G,a,h,c,j,J,lane):
    k=a+h;mask=(1<<c)-1;B=1<<(k-j);rawL=read_segment(yL,v0,k,c,j,J)
    loR=((yRbelow>>j)-J*w0)&(B-1)
    shift=((loR+J*w0)//B)&mask
    return {(v+shift)&mask for v in options(v0,w0,rawL,G,a,h,c,lane)}


def factor(n,k1,G,g,h,c,j):
    a,_=shifts(n);k=a+h;need=max(h+c+1,k+c-j);m=(1<<c)-1;B=1<<(c+1);seen,axes=grid(n,g,k1)
    assert 0<=h and 0<c and h+c<=n-2*a and 1<=j<=k and (k1-1)%(1<<j)==0
    required=((1<<need)-1)|(((1<<(k+c-j))-1)<<j);assert seen&required==required
    bottom_still=G% (1<<(h+c+1))==0
    # If the middle stride digit is zero, an entering one can survive only on
    # the initial carry chain. A bottom forced-zero entry suffices independently.
    size=B*(1<<c);left=[[z] for z in range(size)];right=[[] for _ in range(size)];shiftlo=(G>>h)&(B-1);shiftmid=(G>>(a+h))&(B-1)
    # Enumerate feasible middle digits from the two low observations, including
    # free carries at both cuts unless the bottom prefix forces its entry zero.
    middle={}
    for X,Y,i,jj in product(range(B),range(B),((0,) if bottom_still else (0,1)),(0,1)):
        xp=(X+shiftlo+i)%B;yp=(Y+shiftmid+jj)%B;key=(X^Y,xp^yp);middle.setdefault(key,set()).add((Y&m,yp&m))
    for (v,w),pairs in middle.items():
        for l in range(m+1):
            possible={yp^(((l^y)+(G>>(2*a+h))+e)&m) for y,yp in pairs for e in (0,1)}
            if bottom_still and (v^w)&m==m:
                assert possible==options(v<<h,w<<h,l,G,a,h,c,'bottom')
            for r in possible:right[w+B*r].append(v+B*l)
    for labels in right:labels.sort()
    return [(g,(seen,axes,[([(h,c+1),(k,c)],[left,right])]))]


def verify():
    rng=Random(22218);count=pop=0;carry={};widths=[]
    for n in list(range(12,25))+[64,128,256]:
        a,_=shifts(n);w=n-2*a
        if w<1:continue
        widths.append(n)
        for it in range(1500):
            h=rng.randrange(w);c=rng.randint(1,w-h);k=a+h;j=rng.randint(max(1,k-5),k);J=rng.getrandbits(n-j)|1;K=1+(J<<j);G=rng.getrandbits(n);u=rng.getrandbits(n);N=1<<n;up=(u+G)%N;v=u^(u>>a);z=up^(up>>a);y=(K*v)%N;r=(K*z)%N
            d=max(k+c-j,h+c+1);vl=v% (1<<d);wl=z% (1<<d)
            assert read_segment(y,vl,k,c,j,J)==(v>>k)% (1<<c);count+=1
            if ((v^z)>>h)&((1<<c)-1)!=(1<<c)-1:continue
            for lane,o in [('bottom',0),('middle',a)]:
                if ((u^up)>>(o+h))&((1<<(c+1))-1):continue
                vals=encoded_options(y,r% (1<<k),vl,wl,G,a,h,c,j,J,lane);assert len(vals)==2 and (r>>k)% (1<<c) in vals
                pop+=1;entry=int(((u% (1<<(2*a+h)))+(G% (1<<(2*a+h))))>>(2*a+h));carry[lane,entry]=carry.get((lane,entry),0)+1
    assert len(carry)==4;print('widths',widths,'decoded',count,'two-choice',pop,'incoming',sorted(carry.items()))

if __name__=='__main__':verify()
