"""Exact asymptotic optimization of coordinate supports for a rational low prefix (n=64m)."""
from fractions import Fraction as F
from itertools import combinations
import sys

N,A,B=map(F,(64,30,27))
SLOPES=[F(0),F(1),F(3,2),F(2),F(3)]


def constraints(p,delta):
    low=N-p-delta
    stops={F(0),B}
    for bound in [N,N-delta,low]:
        for j in range(3):
            v=bound-j*B
            if 0<v<B:stops.add(v)
    stops=sorted(stops)
    k0=e0=F(0)
    optional=[]
    for start,end in zip(stops,stops[1:]):
        j=(start+end)/2
        positions=[j+h*B for h in range(3) if j+h*B<N]
        k=sum(v>=low for v in positions)
        if not k:continue
        e=len(positions);count=end-start
        if positions[-1]>=N-delta:
            k0+=k*count;e0+=e*count
        else:
            optional.append((count,k,e))
    ans=[k0+sum(c*k for c,k,e in optional)]
    for l in SLOPES:
        ans.append((A-e0+l*k0+sum(c*max(0,l*k-e) for c,k,e in optional))/(1+l))
    return ans


def optimum(p):
    p=F(p)
    assert 0<=p<=N
    # Lines in the residue endpoints are const or const-delta.
    fixed=[F(0),B]+[N-i*B for i in range(3)]
    mobile=[v-i*B for v in (N,N-p) for i in range(3)]
    turns=sorted({F(0),A/4}|{m-f for f in fixed for m in mobile if 0<m-f<A/4})
    best=(F(-1),0)
    for lo,hi in zip(turns,turns[1:]):
        left,right=constraints(p,lo),constraints(p,hi)
        xs={F(0),F(1)}
        for i,j in combinations(range(len(left)),2):
            diff=left[i]-left[j]
            slope=diff-right[i]+right[j]
            if slope and 0<diff/slope<1:xs.add(diff/slope)
        for x in xs:
            score=min(a+x*(b-a) for a,b in zip(left,right))
            best=max(best,(score,lo+x*(hi-lo)))
    return best


# Breakpoint, optimal saving, and one optimal top width on each endpoint pair.
PIECES=[
    (0,F(5,2),F(15,2),F(15,2),F(15,2),F(15,2)),
    (F(5,2),20,F(15,2),10,F(15,2),0),
    (20,F(71,3),10,10,0,0),
    (F(71,3),27,10,12,F(20,3),6),
    (27,31,12,12,6,6),
    (31,F(89,2),12,15,6,0),
    (F(89,2),64,15,15,0,0),
]
PIECES=[tuple(map(F,p)) for p in PIECES]


def clip(poly,fn):
    if not poly:return []
    out=[]
    u=poly[-1];f=fn(*u)
    for v in poly:
        g=fn(*v)
        if g*f<0:
            h=f/(f-g)
            out.append(tuple(a+h*(b-a) for a,b in zip(u,v)))
        if g>=0:out.append(v)
        u,f=v,g
    return out


def certify():
    ends=[(F(0),0,0),(B,0,0)]
    for j in range(3):
        for v,w in [(0,0),(0,-1),(-1,-1)]:ends.append((N-j*B,v,w))
    lines=set()
    for (a,p,d),(b,q,e) in combinations(ends,2):
        v=(a-b,p-q,d-e)
        if v[1:]!=(0,0):lines.add(v)
    counts=[]
    for l,h,k0,k1,d0,d1 in PIECES:
        score=lambda p:k0+(p-l)*(k1-k0)/(h-l)
        delta=lambda p:d0+(p-l)*(d1-d0)/(h-l)
        cells=[[(l,F(0)),(h,F(0)),(h,A/4),(l,A/4)]]
        cuts={l,h}
        for a,b,c in sorted(lines):
            line=lambda p,d:a+b*p+c*d
            fl,fh=line(l,d0),line(h,d1)
            if fl*fh<0:cuts.add(l+(h-l)*fl/(fl-fh))
            new=[]
            for cell in cells:
                values=[line(*v) for v in cell]
                if min(values)<0<max(values):
                    new.extend((clip(cell,line),clip(cell,lambda p,d:-line(p,d))))
                else:new.append(cell)
            cells=new
        # The lower witness is affine between crossings; every capacity is affine there.
        assert all(min(constraints(p,delta(p)))>=score(p) for p in cuts)
        for cell in cells:
            for j in range(len(SLOPES)+1):
                cell=clip(cell,lambda p,d:constraints(p,d)[j]-score(p))
            if cell:
                p,d=(sum(x)/len(x) for x in zip(*cell))
                assert min(constraints(p,d))<=score(p)
        counts.append(len(cells))
    return counts


def finite_masks():
    from atlas import rational_mask,shifts
    total=0
    for n in range(12,17):
        a,b=shifts(n)
        m=(1<<n)-1
        best=[-n]*(n+1)
        for pos in range(1<<(n-1),m):
            cut=(m^pos).bit_length()
            p=cut-((pos&-pos).bit_length()-1)
            e=pos|(pos>>b)|(pos>>(2*b))
            best[p]=max(best[p],min(pos.bit_count(),a-e.bit_count()))
            total+=1
        for p in range(n+1):
            pos=rational_mask(n,p)
            e=pos|(pos>>b)|(pos>>(2*b))
            assert max(best[:p+1])==min(pos.bit_count(),a-e.bit_count())
    return total


def figure(path):
    from PIL import Image, ImageDraw, ImageFont
    scale=2
    pic=Image.new('RGB',(850*scale,335*scale),'white')
    draw=ImageDraw.Draw(pic)
    font=ImageFont.load_default(size=14*scale)
    def point(x,y):return (round(x*scale),round(y*scale))
    def line(coords,color,width):
        draw.line([point(x,y) for x,y in coords],fill=color,width=width*scale)
    def label(x,y,s,anchor='la',color='#233443'):
        draw.text(point(x,y),s,font=font,fill=color,anchor=anchor)
    def xy(p,t):return 60+765*float(p)/64,255-216*(float(t)-48.5)/8.5
    label(60,5,'Time exponent per 64 seed bits')
    for t in (49,51,53,55,57):
        x,y=xy(0,t);line([(x,y),xy(64,t)],'#d8e1e4',1);label(x-12,y,str(t),'rm')
    for p in range(0,65,8):
        x,y=xy(p,48.5);label(x,y+9,str(p),'ma')
    line([xy(0,48.5),xy(64,48.5)],'#64747d',1)
    y=xy(0,56.5)[1]
    for x in range(60,826,11):line([(x,y),(min(825,x+6),y)],'#74818b',1)
    label(824,y-3,'Unrestricted bound 56.5','rs','#55616c')
    points=[xy(l,N-k0) for l,h,k0,k1,d0,d1 in PIECES]+[xy(64,49)]
    line(points,'#096d72',3)
    for x,y in points:
        draw.ellipse([point(x-3,y-3),point(x+3,y+3)],fill='#096d72')
    label(444,320,'Known low multiplier precision per 64 seed bits','ms')
    pic.save(path)


if __name__=='__main__':
    if sys.argv[1:]==['figure']:
        from pathlib import Path
        figure(Path(__file__).with_name('cuts.png'));sys.exit(0)
    if sys.argv[1:]==['check']:
        print('certified arrangement cells per segment',certify());print('complete integer masks',finite_masks());sys.exit(0)
    print('precision_per_m,saving_per_m,optimal_top_per_m,time_per_m')
    for p in map(F,sys.argv[1:] or range(65)):
        k,top=optimum(p)
        print(p,k,top,N-k,sep=',')
