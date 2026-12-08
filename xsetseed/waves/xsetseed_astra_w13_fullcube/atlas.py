"""Build a band chart, obtain its exact lattice phases, and audit its reported seeds."""
import argparse
import csv
import io
import os
from fractions import Fraction
from pathlib import Path
from random import Random
import subprocess
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'xsetseed_astra_w12_affinesplit'))
from checks import NATIVE_K1, GOLDEN, segments, shifts
from lattice import gs


def phases(n,k1,windows):
    """Exact LLL with incremental Gram--Schmidt updates and a final independent check."""
    a,_=shifts(n)
    N=1<<n
    widths=[2*((1<<(n-a))-1)]+[(1<<size)-1 for _,size in windows]
    coeff=[(pow(k1,-1,N)<<lo)%N for lo,_ in windows]
    d=len(widths)
    basis=[[1,*coeff]]+[[N*int(i==j) for j in range(d)] for i in range(1,d)]
    rows=[[x*w for x,w in zip(row,widths)] for row in basis]
    mu,norm=gs(rows)
    k=1
    while k<d:
        for j in reversed(range(k)):
            v=(mu[k][j]+Fraction(1,2))//1
            if v:
                rows[k]=[x-v*y for x,y in zip(rows[k],rows[j])]
                for l in range(j):mu[k][l]-=v*mu[j][l]
                mu[k][j]-=v
        h=mu[k][k-1]
        if norm[k]>=(Fraction(3,4)-h*h)*norm[k-1]:
            k+=1
            continue
        rows[k],rows[k-1]=rows[k-1],rows[k]
        prior=norm[k-1]
        merged=norm[k]+h*h*prior
        new=h*prior/merged
        norm[k-1],norm[k]=merged,prior*norm[k]/merged
        mu[k][k-1]=new
        for l in range(k-1):mu[k][l],mu[k-1][l]=mu[k-1][l],mu[k][l]
        for i in range(k+1,d):
            prev=mu[i][k]
            mu[i][k]=mu[i][k-1]-h*prev
            mu[i][k-1]=prev+new*mu[i][k]
        k=max(1,k-1)
    assert (mu,norm)==gs(rows)
    assert all(abs(x)<=Fraction(1,2) for row in mu for x in row)
    assert all(norm[i]>=(Fraction(3,4)-mu[i][i-1]**2)*norm[i-1] for i in range(1,d))
    return ''.join(f'{(r[0]//widths[0])%N} {min(N//2,sum(map(abs,r)))}\n' for r in rows)


def band(lo, size):
    return ((1 << size)-1) << lo


def geometry(n, pos, digits):
    _, b = shifts(n)
    word = (1 << n)-1
    cut = (word ^ pos).bit_length()
    top = word ^ ((1 << cut)-1)
    w = top
    for lo, length in segments(pos & ~top):
        for h, c in digits:
            if lo+h < cut and c:
                w |= band(lo+h, min(length+(abs(c)-1).bit_length(), cut-lo-h))
    e = 0
    while w:
        e |= w
        w >>= b
    return e, cut-((pos & -pos).bit_length()-1)


def best(n, p, family, max_inner):
    a, b = shifts(n)
    shapes = []
    for top in range(1, min(a//2+2, max_inner//2)+1):
        end = n-top
        for size in range(1, min(end, max_inner//2-top)+1):
            if family == 'repeat':
                sites = [n-b-size]
            elif family == 'edge':
                sites = [2*b-size]
            else:
                sites = [2*b-size, 2*b-size+max(1, n//32)]
            if min(sites)<0 or max(sites)+size>end or any(v+size>w for v,w in zip(sites,sites[1:])):
                continue
            pos = band(end,top) | sum(band(s,size) for s in sites)
            if pos.bit_count() > max_inner//2:
                continue
            coeff = [(0,1)] if family!='sparse' else [(0,1),(max(1,n//32),-1)]
            e, precision = geometry(n,pos,coeff)
            if precision>p:
                continue
            # Minimize the proven exponent with integral widths.
            cost = max(n-pos.bit_count(), n-a+e.bit_count())
            shapes.append((cost, abs(n-pos.bit_count()-(n-a+e.bit_count())), -pos.bit_count(), pos))
    if not shapes:
        # Finite rounding can collapse a proposed band; other small cases test the edge separately.
        return band(n-1,1) | band(max(0,n-1-p),1)
    return min(shapes)[-1]


def rational_mask(n,p):
    """Integer optimum with a nonempty top band; rounded endpoints may cost a constant."""
    a,b=shifts(n)
    best=(-n,0)
    for delta in range(1,min(n-1,(a+3)//4+1)+1):
        low=n-p-delta
        states={0:(0,0)}
        for j in range(b):
            chain=list(range(j,n,b))
            mandatory=sum(1<<v for v in chain if v>=n-delta)
            options=[]
            for height in range(len(chain)+1):
                mask=sum(1<<v for v in chain[:height] if v>=low)
                if mask&mandatory==mandatory and (height==0 or mask>>(chain[height-1])&1):
                    options.append((mask.bit_count(),height,mask))
            choices={}
            for k,(e,mask) in states.items():
                for dq,dr,add in options:
                    key=k+dq
                    val=(e+dr,mask|add)
                    if key not in choices or val<choices[key]:choices[key]=val
            states=choices
        for k,(e,mask) in states.items():
            if k<n:best=max(best,(min(k,a-e),mask))
    return best[1]


def inverse_digits(p,constant,large):
    levels=(p-1)//min(large) if p and large else 0
    q=abs(constant)**(levels+1)
    coeff={}
    power={0:1}
    for j in range(levels+1):
        scale=constant**(levels-j) * (-1 if constant<0 and (levels+1)%2 else 1)
        for h,c in power.items():coeff[h]=coeff.get(h,0)+c*scale
        nxt={}
        for t,c in power.items():
            for h,v in large.items():
                if t+h<p:nxt[t+h]=nxt.get(t+h,0)-v*c
        power=nxt
    return q,[(h,c) for h,c in sorted(coeff.items()) if c]


def orbit_chart(n,signed,forward):
    """Select a finite-width realization of the closed union of shifted intervals."""
    a,b=shifts(n)
    mask=(1<<n)-1
    terms=sorted(signed)
    assert terms[0][0]==0 and len(dict(terms))==len(terms)
    assert all(0<=h<n and abs(c)==1 for h,c in terms)
    eta=Fraction(1)
    for _ in terms:
        lim=-(-1//eta)
        count=(lim+1)**(len(terms)+1)
        small=Fraction(30,64)/(8*count*64*count*(count+1)*(lim+1))
        if not any(small*n<h<eta*n for h,_ in terms):
            certified=sum(h<eta*n for h,_ in terms)
            break
        eta=small
    length=max(1,a//4)
    baseline=band(n-length,length)
    winner=(max(n-length,n-a+geometry(n,baseline,[(0,1)])[0].bit_count()),baseline,1,[(0,1)])
    for split in range(1,len(terms)+1):
        constant=sum(c<<h for h,c in terms[:split])
        large=dict(terms[split:])
        for length in range(1,max(2,a//4+1)):
            pos=band(2*b-length,length)&mask
            while True:
                new=pos
                for h in large:new|=(pos<<h)&mask
                if pos==new:break
                pos=new
            k=max(1,(a+length)//4)
            if pos.bit_count()>k:continue
            top=0
            while pos.bit_count()<k or not top:
                top+=1
                pos|=1<<(n-top)
            e,p=geometry(n,pos,[(0,1)])
            q,coeff=(inverse_digits(p,constant,large) if forward else
                     (1,[(0,constant),*large.items()]))
            e,_=geometry(n,pos,coeff)
            cut=(mask^pos).bit_length()
            pairs=sum(lo+h<cut for lo,_ in segments(pos&((1<<cut)-1)) for h,c in coeff)
            if split!=certified and (pairs>4*len(terms)+8 or len(list(segments(e)))>4*len(terms)+8):
                continue
            load=pairs*(q-1).bit_length()
            cost=max(n-pos.bit_count()+load, n-a+e.bit_count()+4*load)
            if cost<winner[0]:winner=(cost,pos,q,coeff)
    return winner[1:]


def cases(n):
    rng = Random(0x13b091+n)
    m = (1 << n)-1
    a,b = shifts(n)
    for j,(name,mat) in enumerate([('repeat','dense'), ('edge','singular'), ('sparse','shared')]):
        p = [b, n-2*b, 2*max(1,n//32)][j]
        span = n if n<64 else [24,18,18][j]
        pos = best(n,p,name,span)
        h=max(1,n//32)
        q,digits = [(3,[(0,-1)]), (1,[(0,1)]), (1,[(0,1),(h,-1)])][j]
        e,actual = geometry(n,pos,digits)
        assert actual<=p
        residue = sum(c<<s for s,c in digits)*pow(q,-1,1<<p) % (1<<p)
        inverse = residue | (rng.getrandbits(n-p) << p)
        k1 = (NATIVE_K1 if j==0 else rng.getrandbits(n)) | 1
        g = [GOLDEN, rng.getrandbits(n) << 1, rng.getrandbits(n)][j]
        yield name, mat, span, pos, q, digits, e, k1&m, pow(inverse,-1,m+1), g&m, 'plant' if (n+j)%3 else 'uniform'
    # All four windows of the half-precision construction, including native rounding.
    delta=max(1, (50*n+575)//576)
    length=max(1, (5*n)//576)
    pos=band(n-delta,delta)|band(n-b-delta,delta)|band(b-length,length)|band(2*b-length,length)
    e,p=geometry(n,pos,[(0,1)])
    inv2=(pow(3,-1,1<<p) if p else 0)|(rng.getrandbits(n-p)<<p)
    yield 'half-four','shared',min(n,max(pos.bit_count(),17)),pos,3,[(0,1)],e,rng.getrandbits(n)|1,pow(inv2,-1,1<<n),rng.getrandbits(n),'plant'
    # At small n the asymptotic corridor may round into the top band. This split
    # forces an active shifted numerator and nontrivial quotient phases at every width.
    delta=max(1,n//12)
    pos=band(n-delta,delta)|band(n//3,max(1,n//16))
    digits=[(0,5),(max(2,n//8),-1)]
    e,p=geometry(n,pos,digits)
    inv2=sum(c<<h for h,c in digits)*pow(3,-1,1<<p)%(1<<p) | (rng.getrandbits(n-p)<<p)
    yield 'signed-digits','dense',max(2*pos.bit_count(),min(16,n)),pos,3,digits,e,rng.getrandbits(n)|1,pow(inv2,-1,1<<n),GOLDEN&m,'plant'
    # Start lower than the asymptotic optimum to exercise multiple orbit images
    # at these small widths. Truncate the geometric inverse at the required precision.
    shifts_big=[max(2,n//12),max(3,n//7)]
    k2=(1+(1<<shifts_big[0])-(1<<shifts_big[1])) & m
    pos=1 << (b+b//2)
    while True:
        new=(pos | (pos<<shifts_big[0]) | (pos<<shifts_big[1]))&m
        if new==pos:break
        pos=new
    pos |= band(n-max(1,n//16),max(1,n//16))
    e,p=geometry(n,pos,[(0,1)])
    coeff={0:1}
    power={0:1}
    for _ in range(p//shifts_big[0]):
        layer={}
        for t,c in power.items():
            for h,sig in zip(shifts_big,(-1,1)):
                if t+h<p:layer[t+h]=layer.get(t+h,0)+sig*c
        for h,c in layer.items():coeff[h]=coeff.get(h,0)+c
        power=layer
    digits=[(h,c) for h,c in sorted(coeff.items()) if c]
    e,_=geometry(n,pos,digits)
    yield 'orbit','shared',max(min(13,n),pos.bit_count()),pos,1,digits,e,rng.getrandbits(n)|1,k2,rng.getrandbits(n),'plant'
    dirs=[(0,1),(max(2,n//12),1),(max(3,n//7),-1)]
    pos,q,digits=orbit_chart(n,dirs,True)
    e,_=geometry(n,pos,digits)
    yield 'auto-orbit','singular',max(min(15,n),2*pos.bit_count()),pos,q,digits,e,k1&m,k2,GOLDEN&m,'plant'
    precision=[n//2,max(1,n//9),b][n%3]
    pos=rational_mask(n,precision)
    e,p=geometry(n,pos,[(0,1)])
    q=1 if n%2 else 3
    inv2=pow(q,-1,1<<precision)|(rng.getrandbits(n-precision)<<precision)
    yield 'auto-rational','shared',max(min(15,n),pos.bit_count()),pos,q,[(0,1)],e,rng.getrandbits(n)|1,pow(inv2,-1,1<<n),rng.getrandbits(n),'plant'
    # J(2^b-H) is small modulo 2^(2b); only b bits are needed for the chart.
    residual=(1<<max(1,n//16))+1
    generator=(1<<b)-3
    delta=max(1,(a-2*(residual-1).bit_length())//5)
    pos=band(n-delta,delta)|band(n-b-delta,delta)
    e,p=geometry(n,pos,[(0,-residual)])
    inv2=(residual*pow(generator,-1,1<<(2*b)))%(1<<(2*b)) | (rng.getrandbits(n-2*b)<<(2*b))
    yield 'generator','dense',max(min(16,n),2*pos.bit_count()),pos,3,[(0,-residual)],e,rng.getrandbits(n)|1,pow(inv2,-1,1<<n),GOLDEN&m,'plant'
    if n in (12,24,64):
        span=min(18,n)
        pos=best(n,b,'repeat',span)
        e,_=geometry(n,pos,[(0,1)])
        yield 'zero-stride','shared',span,pos,1,[(0,1)],e,NATIVE_K1&m,1,0,'plant' if n==12 else 'uniform'


def audit(widths):
    print('family,matrix,target,n,domain_bits,k,e,precision,oracle_points,records,probes,checked_pairs,component_checks,hits',flush=True)
    for n in widths:
        for name,mat,span,pos,q,digits,e,k1,k2,g,target in cases(n):
            data=str(len(digits))+'\n'+''.join(f'{h} {c}\n' for h,c in digits)+phases(n,k1,list(segments(e)))
            proc=subprocess.run([os.environ.get('ATLAS_BIN',str(HERE/'.atlas')), *map(str,[n,span,k1,k2,g,pos,q,mat,target])],
                                input=data,text=True,capture_output=True)
            if proc.returncode:
                raise RuntimeError((n,name,proc.stderr))
            row=next(csv.reader(io.StringIO(proc.stdout)))
            assert int(row[3])==e.bit_count()
            print(','.join([name,mat,target,*row]),flush=True)


def supplied(args):
    mode,n,k1,k2,g,t,*certificate=args
    n,k1,k2,g,t=map(lambda v:int(v,0),(n,k1,k2,g,t))
    if mode=='solve-rational':
        p,q,c=map(lambda v:int(v,0),certificate)
        assert (q*pow(k2,-1,1<<n)-c)%(1<<p)==0
        pos=rational_mask(n,p);terms=[f'0:{c}']
    elif mode=='solve-orbit':
        direction,*terms=certificate
        assert direction in ('direct','inverse')
    else:
        pos,q,*terms=certificate
        pos,q=int(pos,0),int(q,0)
    digits=[tuple(int(v,0) for v in term.split(':')) for term in terms]
    if mode=='solve-orbit':
        expected=k2 if direction=='direct' else pow(k2,-1,1<<n)
        assert sum(c<<h for h,c in digits)%(1<<n)==expected
        pos,q,digits=orbit_chart(n,digits,direction=='direct')
    e,p=geometry(n,pos,digits)
    assert (q*pow(k2,-1,1<<n)-sum(c<<h for h,c in digits))% (1<<p)==0
    if q>(1<<31)-1 or any(not -(1<<31)<=c<(1<<31) for _,c in digits):
        a,_=shifts(n)
        pos=band(n-max(1,a//4),max(1,a//4));q,digits=1,[(0,1)]
        e,_=geometry(n,pos,digits)
        print('Using the top-band chart for this wide native certificate.',file=sys.stderr)
    rows=sys.stdin.read().split()
    if len(rows)!=2*n:raise ValueError('supply n pairs of left/right row masks on stdin')
    data=(str(len(digits))+'\n'+''.join(f'{h} {c}\n' for h,c in digits)+' '.join(rows)+'\n'+
          phases(n,k1,list(segments(e))))
    subprocess.run([os.environ.get('ATLAS_BIN',str(HERE/'.atlas')),*map(str,[n,n,k1,k2,g,pos,q,'input',t])],
                   input=data,text=True,check=True)


def supplied_audit():
    n=12;a,b=shifts(n);N=1<<n;m=N-1
    k1=NATIVE_K1&m;g=GOLDEN&m;seed=47
    rows=''.join(f'{1<<i} {1<<(n-1-i)}\n' for i in range(n))
    examples=[('solve',[band(10,2)|band(5,1),1,'0:1'],1),
              ('solve-rational',[n//2,3,-1],(-3)%N),
              ('solve-orbit',['direct','0:1','2:1','6:-1'],(1+4-64)%N),
              ('solve-orbit',['inverse','0:1','3:-1'],pow(-7,-1,N))]
    for mode,cert,k2 in examples:
        def f(z):
            v=z&m;y=((v^(v>>a))*k1)&m
            return ((y^(y>>b))*k2)&m
        vals=[f(u)^int(f'{f(u+g):0{n}b}'[::-1],2) for u in range(N)]
        for target in (vals[seed],0):
            args=[sys.executable,'-B',str(HERE/'atlas.py'),mode,n,k1,k2,g,target,*cert]
            out=subprocess.run(list(map(str,args)),input=rows,text=True,capture_output=True,check=True)
            hits=sorted(map(int,out.stdout.split()))
            assert hits==[i for i,t in enumerate(vals) if t==target]
            print(n,mode,target,len(hits),sep=',')


if __name__=='__main__':
    if sys.argv[1:]==['supplied-audit']:
        supplied_audit();sys.exit(0)
    if len(sys.argv)>1 and sys.argv[1] in ('solve','solve-orbit','solve-rational'):
        supplied(sys.argv[1:]);sys.exit(0)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('widths',nargs='*',type=int)
    args=p.parse_args()
    audit(args.widths or [*range(12,25),64])
