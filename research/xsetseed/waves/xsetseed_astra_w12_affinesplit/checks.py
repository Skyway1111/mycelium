"""Generate exact LLL grids, run each finite solver, or check the physical gadgets."""
import argparse
from fractions import Fraction
from math import comb
from pathlib import Path
from random import Random
import subprocess
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "xsetseed_astra_w3_lll"))
from lattice import lll, det

NATIVE_K1 = 0xbf58476d1ce4e5b9
NATIVE_K2 = 0x94d049bb133111eb
GOLDEN = 0x9e3779b97f4a7c15


def shifts(n):
    return (30*n+32)//64, (27*n+32)//64


def segments(bits):
    while bits:
        low = (bits & -bits).bit_length()-1
        end = low
        while (bits >> end) & 1:
            end += 1
        yield low, end-low
        bits ^= ((1 << (end-low))-1) << low


def phases(n, k1, windows):
    a, _ = shifts(n)
    mod = 1 << n
    weights = [2*((1 << (n-a))-1)] + [(1 << size)-1 for _, size in windows]
    coeff = [(pow(k1, -1, mod) << start) % mod for start, _ in windows]
    basis = [[1, *coeff]] + [[0, *[int(i == j)*mod for j in range(len(coeff))]] for i in range(len(coeff))]
    scaled = lll([[q*w for q, w in zip(row, weights)] for row in basis])
    rows = [[q//w for q, w in zip(row, weights)] for row in scaled]
    assert abs(det(rows)) == mod**len(coeff)
    assert all(all((row[0]*c-r) % mod == 0 for c, r in zip(coeff, row[1:])) for row in rows)
    return ''.join(f'{row[0] % mod} {min(mod//2, sum(abs(v)*w for v,w in zip(row,weights)))}\n' for row in rows)


def cases(n):
    mod = 1 << n
    m = mod-1
    a, b = shifts(n)
    rng = Random(0x12aff1+n)
    dense = rng.randrange(mod) | 1
    stride = (GOLDEN if n % 3 else (GOLDEN << 1)) & m
    native = n == 64
    span = 18 if native else n
    # mode, matrix, span, k, ell, positions, k1,k2,g,planted,p,q,sign,rowrank,windows
    for sign, family in ((1, 'dense'), (-1, 'singular')):
        h = max(2, n//4)
        allowed = [j for j in range(h, n-h) if j < b or j-b >= h]
        k = min(a//2, len(allowed), 7 if native else n)
        used = allowed[:k]
        pos = sum(1 << i for i in used)
        inverse = (sign+((rng.randrange(1 << h)|1) << (n-h))) % mod
        # Use two disjoint bands in the native slices even at reduced chart dimension.
        if native:
            used = allowed[:3]+allowed[-(k-3):]
            pos = sum(1 << i for i in used)
        yield ('safe',family,span,k,0,pos,dense,pow(inverse,-1,mod),stride,
               int(native or sign==1 or n%2),1,1,sign,0,list(segments(pos)))
    # A free top band absorbs the change of the high-half multiplier error.
    for sign,family in ((1,'dense'),(-1,'singular')):
        h=n//2
        delta=max(1,(a-2*(b-h)+3)//6)
        low=max(1,min(b, b-h+delta))
        delta=max(delta,h-b+low)
        pos=((1<<low)-1)<<(b-low) | ((1<<delta)-1)<<(n-delta)
        affect=pos
        shifted=((1<<delta)-1)<<(n-delta)
        while shifted:
            affect|=shifted
            shifted>>=b
        inverse=(sign+((rng.randrange(1<<h)|1)<<(n-h)))%mod
        yield ('noise',family,span,delta+low,delta,pos,dense,pow(inverse,-1,mod),stride,
               int(native or sign==1 or n%2),1,1,sign,0,list(segments(affect)))
    for num, den, family in ((3, 1, 'dense'), (-3, 5, 'shared')):
        k = max(2, (a-(abs(num)-1).bit_length())//2)
        if native: k = 7
        ratio = Fraction(abs(num)*(1 << k), den)
        ell = max(1,(int(-(-ratio.numerator//ratio.denominator))-1).bit_length())
        inv2 = num*pow(den,-1,mod) % mod
        yield ('rational',family,span,k,ell,(1 << k)-1,
               NATIVE_K1&m,pow(inv2,-1,mod),stride,int(native or den>1 or n%2==0),
               num,den,1,0,[(0,ell)])
    # A rational low half, an arbitrary high half, and two varying output bands.
    for num,den,family in ((5,3,'dense'),(-3,5,'singular')):
        h=n//2
        options=[]
        for low in range(1,b+1):
            for delta in range(1,min(a//2,n//2)+1):
                ell=max(1,(int(-(-(abs(num)*(1<<low))//den))-1).bit_length())
                start=b-ell
                if start<0 or start+delta<h or start+low>n-delta: continue
                k=low+delta
                if native and 2*k>span: continue
                pos=((1<<low)-1)<<start|((1<<delta)-1)<<(n-delta)
                varied=((1<<ell)-1)<<start|((1<<delta)-1)<<(n-delta)
                affected=0
                while varied:
                    affected|=varied;varied>>=b
                load=Fraction(den)+Fraction(abs(num)*(1<<low),1<<ell)
                cost=Fraction(1<<(n-k))*load+(1<<(n-a+affected.bit_count()))*load**2
                options.append((cost,k,ell,pos,list(segments(affected))))
        _,k,ell,pos,windows=min(options)
        lower=1<<(n-h)
        inverse=num*pow(den,-1,lower)%lower | ((rng.randrange(1<<h)|1)<<(n-h))
        yield ('mixed',family,span,k,ell,pos,dense,pow(inverse,-1,mod),stride,
               int(native or num>0 or n%2),num,den,1,0,windows)
    # Only the residue modulo 2^(n-start) has the rational description.
    num, den = -5, 3
    k = max(2,(a-3)//2)
    if native: k=7
    ell=(int(-(-(abs(num)*(1 << k))//den))-1).bit_length()
    start=b-ell
    assert start>=1
    lower=1<<(n-start)
    inverse=num*pow(den,-1,lower)%lower | ((rng.randrange(1<<start)|1)<<(n-start))
    yield ('rational','singular',span,k,ell,((1<<k)-1)<<start,dense,pow(inverse,-1,mod),stride,
           int(native or n%2),num,den,1,0,[(start,ell)])
    p = max(1,span//8)
    for r,plant in [(2*p,1),(max(1,2*p-1),0)]:
        yield ('forward','prefix',span,0,p,0,dense,NATIVE_K2&m,stride,plant,1,1,1,r,[])
    yield ('forward','aligned',span,0,p,0,NATIVE_K1&m,NATIVE_K2&m,stride,int(native or n%2),1,1,1,p,[])
    # A true all-zero-carry trace with one free endpoint per shift edge.
    oddlane = sum(1 << j for j in range(n) if (j//a)%2==0)
    d = min(18,oddlane.bit_count())
    sites = sorted(rng.sample([j for j in range(n) if oddlane>>j&1],d))
    pos = sum(1 << j for j in sites)
    p = max(1,d//8)
    yield ('refined','prefix',d,0,p,pos,NATIVE_K1&m,dense,m^pos,1,1,1,1,2*p,[])
    if n == 12:
        yield ('forward','prefix',n,0,2,0,dense,NATIVE_K2&m,stride,0,1,1,1,0,[])
        yield ('rational','shared',n,2,2,3,NATIVE_K1&m,1,0,1,1,1,1,0,[(0,2)])
        yield ('safe','leftonly',n,2,0,3,NATIVE_K1&m,1,0,1,1,1,1,0,[(0,2)])
    if native:
        used=sum(1<<j for j in allowed[:a//2])
        inv2=(-1+(((1<<(n//4))-15)<<(3*n//4)))%mod
        yield ('safe','shared',20,a//2,0,used,dense,pow(inv2,-1,mod),stride,
               1,1,1,-1,0,list(segments(used)))
        yield ('forward','prefix',12,0,8,0,NATIVE_K1,NATIVE_K2,GOLDEN,1,1,1,1,16,[])
        # P=2^(n/16)+1 and Q=2^(n/32)+1, with a free top band of n*12/64 bits.
        num,den,start,k,ell=17,5,12,13,15
        lower=1<<(n-start)
        inv2=num*pow(den,-1,lower)%lower | ((rng.randrange(1<<start)|1)<<(n-start))
        yield ('rational','shared',20,k,ell,((1<<k)-1)<<start,dense,pow(inv2,-1,mod),stride,
               1,num,den,1,0,[(start,ell)])
        # A second native interval with multiple numerator and denominator bits.
        yield ('rational','singular',span,7,9,127,dense,9*pow(35,-1,mod)%mod,
               stride,1,35,9,1,0,[(0,9)])


def solver_run(widths):
    print('n,mode,matrix,domain_bits,chart_bits,prefix_bits,localized_rows,planted,oracle_points,list_records,bucket_probes,verification_checks,component_checks,answers', flush=True)
    for n in widths:
        for mode,family,span,k,ell,pos,k1,k2,g,plant,p,q,sign,r,windows in cases(n):
            args = [mode,n,span,k,ell,pos,k1,k2,g,family,plant,p,q,sign,r]
            proc = subprocess.run([str(HERE/'.audit'), *map(str,args)], input=phases(n,k1,windows) if windows else '',
                                  text=True,stdout=subprocess.PIPE,check=True)
            print(proc.stdout.strip(),flush=True)


def reduction_basis(values):
    piv = {}
    for v in values:
        while v:
            i = v.bit_length()-1
            if i not in piv:
                piv[i] = v
                break
            v ^= piv[i]
    return piv


def orthogonal(width, gens):
    piv = reduction_basis(gens)
    normals = []
    for j in range(width):
        if j in piv:
            continue
        row = 1 << j
        for i,v in sorted(piv.items()):
            if (row & v).bit_count() & 1:
                row ^= 1 << i
        normals.append(row)
    return normals


def extend_basis(values, width):
    values=list(values);piv=reduction_basis(values)
    assert len(piv)==len(values)
    for i in range(width):
        v=1<<i
        while v and v.bit_length()-1 in piv: v^=piv[v.bit_length()-1]
        if v:
            piv[v.bit_length()-1]=v
            values.append(1<<i)
    assert len(values)==width
    return values


def invertible_observer(gens,n,parity):
    m=(1<<n)-1
    left=[v&m for v in gens]
    spare=extend_basis(left,n)[len(left):]
    right=extend_basis([v>>n for v in gens],n)
    dest=extend_basis([v^(spare[0 if parity else j//3] if j%3==2 else 0) for j,v in enumerate(left)],n)
    piv={}
    for v,w in zip(right,dest):
        while v.bit_length()-1 in piv:
            v0,w0=piv[v.bit_length()-1]
            v^=v0;w^=w0
        assert v
        piv[v.bit_length()-1]=(v,w)
    cols=[]
    for i in range(n):
        v,w=1<<i,0
        while v:
            v0,w0=piv[v.bit_length()-1]
            v^=v0;w^=w0
        cols.append(w)
    assert len(reduction_basis(cols))==n
    tables=[]
    for i in range(0,n,8):
        tab=[0]
        for col in cols[i:i+8]: tab+= [col^v for v in tab]
        tables.append(tab)
    def syndrome(pair):
        acc=pair&m
        hi=pair>>n
        for tab in tables:
            acc^=tab[hi&255];hi>>=8
        return acc
    return syndrome


def gadget(n, limit=10000, wide=False):
    a,b = shifts(n)
    if wide:
        assert n%64==0
        h,e=a//2,n//32
        sites=[i for i in range((h-1)//2) if h+2+2*i!=b]
        r=len(sites)
        assert b-h==12*(n//64) and 3*r+a+4*e<n
    else:
        r=(b-6)//6
        h,e=2*r+2,n//8
        sites=list(range(r))
        assert r>=1 and 3*h<=b<a and b+2*h<n-e
    mod=1<<n
    m=mod-1
    rng=Random(120000+n)
    source = 1+(1<<b)
    enc = lambda x: sum(((x>>i)&1) << (1+2*j) for i,j in enumerate(sites))
    free=enc((1<<r)-1)*(1+(1<<h))
    assert not (free & (free>>a))
    g=carry=0
    for i in range(n):
        pinned=1^((free>>i)&1)
        g|=(pinned^carry)<<i
        if pinned:
            carry=(source>>i)&1
    kbase=-(1+(1<<h))
    k1=(kbase+(rng.randrange(1<<e)|1)*(1<<(n-e)))&m
    k2=(-1+(rng.randrange(1<<e)|1)*(1<<(n-e)))&m
    def pair(x,y,actual):
        u=source+enc(x)+(enc(y)<<h)
        uh=(u+g)&m
        assert uh == (u^(m^free))
        def mix(v):
            v^=v>>a
            mid=(v*(k1 if actual else kbase))&m
            w=mid^(mid>>b)
            assert v&1 and w&1
            return (w*(k2 if actual else -1))&m
        return mix(u)|(mix(uh)<<n)
    base=pair(0,0,False)
    gens=[]
    for i in range(r):
        x=1<<i
        u=pair(x,0,False)^base
        v=pair(0,x,False)^base
        gens.extend([u,v,pair(x,x,False)^base^u^v])
    graphs=[] if wide else [invertible_observer(gens,n,parity) for parity in (False,True)]
    top=m^((1<<(n-e))-1)
    affected=top|(top>>b)
    for j in range(n):
        if affected>>j&1: gens.extend([1<<j,1<<(n+j)])
    if wide:
        for j in range(n-a,n):
            v=1<<j
            gens.append((v^(v>>b))<<n)
    normals=orthogonal(2*n,gens)
    rows=[1<<(h+2+2*j) for j in sites]
    if wide: rows=[v|(v<<b) for v in rows]

    obs_dis=rows+normals[:n-r]
    obs_ip=[sum(rows)]+normals[:n-1]
    assert len(reduction_basis(obs_dis))==len(reduction_basis(obs_ip))==n
    full=(1<<r)-1
    allpairs=(1<<(2*r))<=limit
    if allpairs: samples=((i,j) for i in range(full+1) for j in range(full+1))
    else: samples=[(v,w) for v in (0,full) for w in (0,full)]+[(rng.randrange(1<<r),rng.randrange(1<<r)) for _ in range(limit)]
    baseline=pair(0,0,True);count=accept_dis=accept_ip=0
    disrows=[];iprows=[]
    for x,y in samples:
        diff=pair(x,y,True)^baseline
        product=sum(((diff&row).bit_count()&1)<<i for i,row in enumerate(rows))
        assert product==x&y
        assert all(not ((v&diff).bit_count()&1) for v in normals[:n-1])
        dis=product==0
        ip=not(product.bit_count()&1)
        if graphs:
            base_diff=pair(x,y,False)^base
            assert (graphs[0](base_diff)==0)==dis and (graphs[1](base_diff)==0)==ip
        accept_dis+=dis;accept_ip+=ip;count+=1
        if allpairs:
            if not y: disrows.append(0);iprows.append(0)
            disrows[-1]|=int(dis)<<y
            iprows[-1]|=int(ip)<<y
    if allpairs:
        # Signed IP table is a bent function of the concatenated 2r variables.
        spectra=[1 if (iprows[x]>>y)&1 else -1 for x in range(1<<r) for y in range(1<<r)]
        stride=1
        while stride<len(spectra):
            for off in range(0,len(spectra),2*stride):
                for j in range(off,off+stride):
                    a0,a1=spectra[j],spectra[j+stride]
                    spectra[j],spectra[j+stride]=a0+a1,a0-a1
            stride*=2
        assert set(map(abs,spectra))=={1<<r}
    rank=len(reduction_basis(disrows)) if allpairs else '-'
    if allpairs:
        assert rank==1<<r and accept_dis==3**r
        assert len(reduction_basis(iprows))==r+1
    return n,("wide" if wide else "guarded"),r,e,count,accept_dis,accept_ip,rank,len(reduction_basis(gens)),count if graphs else 0


def dyadic_wall(n):
    _,b=shifts(n)
    mod=1<<n
    inv2=(1<<((n+1)//2))-1
    rng=Random(668+n)
    profiles=points=0
    maximum=7 if n==64 else b
    for start in range(b):
        for k in range(1,min(b-start,maximum)+1):
            ell=b-start
            fixed=rng.randrange(mod)&~(((1<<k)-1)<<start)
            labels=set()
            for value in range(1<<k):
                x=fixed|(value<<start)
                w=x*inv2 % mod
                labels.add(w & ~(((1<<ell)-1)<<start))
            assert len(labels)==1<<k
            profiles+=1;points+=1<<k
    # Every odd residue at short prefix width, plus two native full-word controls.
    p=min(5,b);r=p-1
    multipliers=[1+2*i for i in range(1<<(p-1))]+[NATIVE_K2,inv2]
    prefix_pairs=0
    for multiplier in multipliers:
        for x in range(1<<r):
            for y in range(1<<r):
                yl=(x+((x+y)<<b))%mod
                xl=((yl^(yl>>b))*multiplier) % (1<<p)
                xh=(y*multiplier) % (1<<p)
                assert (xl==xh)==(x&y==0)
                prefix_pairs+=1
    return n,profiles,points,prefix_pairs


def ambient_ranks(n):
    N=1<<n
    m=N-1
    _,b=shifts(n)
    mix=lambda x: ((x^(x>>b))*NATIVE_K2)&m
    for family in ('left','rotate','singular'):
        def syndrome(x,y):
            x,y=mix(x),mix(y)
            if family=='left': return x
            if family=='rotate': return x^(((y<<1)|(y>>(n-1)))&m)
            return (x&(m>>1))^(y&(1<<(n-1)))
        min_rank=min_fourier=N*N
        for t in range(N):
            points=[(x,y) for x in range(N) for y in range(N) if syndrome(x,y)==t]
            assert len(points)==N
            rows=[sum(1<<(((x-u)&m)*N+((y-v)&m)) for x,y in points) for u in range(N) for v in range(N)]
            rank=len(reduction_basis(rows))
            fourier=0
            for u in range(N):
                for v in range(N):
                    cnt=[0]*N
                    for x,y in points: cnt[(u*x+v*y)&m]+=1
                    fourier+=cnt[:N//2]!=cnt[N//2:]
            assert min(rank,fourier)>=N
            if family=='left': assert rank==fourier==N
            min_rank,min_fourier=min(min_rank,rank),min(min_fourier,fourier)
        yield n,family,N,min_rank,min_fourier


def layer_count(r):
    assert r%2==0
    k=round(2*r/5)
    side=comb(r//2,k)
    edges=comb(r,2*k)*comb(2*k,k)
    partitions=comb(r,r//2)
    multiplicity=comb(r-2*k,r//2-k)
    assert partitions*side**2==edges*multiplicity
    assert all(comb(t,k)*comb(r-t,k)<=side**2 for t in range(r+1))
    if r<=12:
        layer=[x for x in range(1<<r) if x.bit_count()==k]
        assert edges==sum(not(x&y) for x in layer for y in layer)
    return r,k,edges,side,(2*edges+side-1)//side


def supplied_case_check():
    n=12
    m=(1<<n)-1
    a,b=shifts(n)
    seen=set()
    rows=''.join(f'{1<<i} {1<<(n-1-i)}\n' for i in range(n))
    def reverse(x):
        return int(f'{x:012b}'[::-1],2)
    for mode,_,span,k,ell,pos,k1,k2,g,_,p,q,sign,r,windows in cases(n):
        if mode in seen: continue
        seen.add(mode)
        def mix(u):
            u &= m
            y=k1*(u^(u>>a))&m
            return k2*(y^(y>>b))&m
        def obs(u):
            return mix(u)^reverse(mix(u+g))
        seed=311 & (pos if mode=='refined' else m)
        target=obs(seed)
        oracle=[v for v in range(1<<n) if (mode!='refined' or (v&~pos)==0) and obs(v)==target]
        # Both halves invertible, zero simultaneous low-only rows on the forward cut.
        args=[mode,n,span,k,ell,pos,k1,k2,g,'input',f't={target}',p,q,sign,0]
        output=subprocess.run([str(HERE/'.audit'),*map(str,args)],input=rows+(phases(n,k1,windows) if windows else ''),
                              text=True,stdout=subprocess.PIPE,check=True).stdout
        assert sorted(map(int,output.split()))==oracle
    print(len(seen),'supplied-matrix and supplied-target comparisons passed')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('job',choices=['solve','gadget','wall','spectral','cover','supplied'])
    parser.add_argument('widths',nargs='*',type=int)
    args=parser.parse_args()
    if args.job=='solve':
        solver_run(args.widths or [*range(12,25),64])
    elif args.job=='supplied':
        supplied_case_check()
    elif args.job=='cover':
        print('r,k,layer_edges,balanced_side,incidence_lower_bound')
        for r in args.widths or [6,10,12,20,30,40,60,100]:
            print(*layer_count(r),sep=',')
    elif args.job=='spectral':
        print('n,matrix,targets,min_binary_rank,min_cyclic_fourier_support')
        for n in args.widths or [2,3,4]:
            for row in ambient_ranks(n): print(*row,sep=',')
    elif args.job=='wall':
        print('n,bands,points,abstract_prefix_pairs')
        for n in args.widths or [*range(12,25),64]:
            print(*dyadic_wall(n),sep=',')
    else:
        print('n,construction,r,arbitrary_high_bits,pairs,disjoint,even_inner_product,gf2_disjoint_rank,span_bound_rank,invertible_base_pairs')
        for n in args.widths or [32,48,64,96,128,192,256,512]:
            print(*gadget(n,66000 if n<=128 else 2500),sep=',',flush=True)
            if n%64==0:
                print(*gadget(n,66000 if n==64 else 2500,wide=True),sep=',',flush=True)
