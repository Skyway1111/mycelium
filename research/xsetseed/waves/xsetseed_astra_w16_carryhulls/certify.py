"""Small exhaustive and native slice checks of the structural lemmas."""
from itertools import product
from random import Random
from solvers import bad, band, invshift, lin, mix, packing, saddle, shifts, signed_mask, strip
from audit import matrix

def dyadic():
    maxdigits=6
    leaves=[1]
    for k in range(1,maxdigits+1):
        best=0
        for ds in product(range(4),repeat=k):
            x,y=1,0
            for g in ds:
                x,y=x*(4-g).bit_count()+y*(3-g).bit_count(),x*g.bit_count()+y*(g+1).bit_count()
            best=max(best,x+y)
        leaves.append(best)
    assert leaves==[1,3,8,21,55,144,377]
    return sum(4**k for k in range(maxdigits+1)),leaves[-1]


def affine_blocks():
    from functools import cache
    tested=0
    for B in range(1,8):
        Q=1<<B
        for d in range(Q+1):
            for c in (0,1):
                @cache
                def minimum(lo,w):
                    outs=[(x+d)%Q for x in range(lo,lo+(1<<w))]
                    carries=[int(x+d>=Q) for x in range(lo,lo+(1<<w))]
                    if c not in carries: return 0
                    directions=[outs[1<<i]^outs[0] for i in range(w)]
                    if all(v==c for v in carries) and all(v==outs[0]^lin(directions,i) for i,v in enumerate(outs)):
                        return 1
                    return minimum(lo,w-1)+minimum(lo+(1<<(w-1)),w-1)
                if d in (0,Q):
                    expected=int(c==int(d==Q))
                else:
                    scale=2*(d&-d)
                    expected=((d if c else Q-d)+scale-1)//scale
                assert minimum(0,B)==expected
                tested+=1
    cases=0
    for B,maxdigits in [(2,6),(3,4),(4,3)]:
        Q=1<<B
        def row(d):
            if d in (0,Q):
                return int(d==0),int(d==Q)
            scale=2*(d&-d)
            return (Q-d+scale-1)//scale,(d+scale-1)//scale
        for k in range(1,maxdigits+1):
            best=0
            for ds in product(range(Q),repeat=k):
                x,y=1,0
                for g in ds:
                    a,b=row(g);c,d=row(g+1)
                    x,y=a*x+c*y,b*x+d*y
                best=max(best,x+y)
                cases+=1
            x,y=1,0
            for _ in range(k):
                x,y=(Q//2)*x+(Q//4)*y,x+y
            assert best==x+y
    return tested,cases

def strips():
    rng=Random(1602)
    cases=points=0
    for n in [*range(12,25),64]:
        for i in range(24):
            w=min(n,rng.randrange(5,14) if n!=64 else rng.randrange(10,16))
            s=rng.randrange(n-w+1)
            end=s+w
            j=rng.randrange(w+1)
            D=((rng.getrandbits(n-s-j)|1)<<(s+j))% (1<<n) if i%8 else 0
            m=max(0,w-j) if D else 0
            extras=set()
            for _ in range(1+i%5):
                extras.add((rng.getrandbits(s),rng.getrandbits(n-end)))
            extra=list(extras)
            l=rng.randint(0,m)
            r=rng.randint(max(1,w-3),min(n,w+5))
            a,b=matrix(n,rng,('full','split','same')[i%3])
            mask=(1<<r)-1
            a=[v&mask for v in a];b=[v&mask for v in b]
            x=extra[0][0]|(rng.getrandbits(w)<<s)|(extra[0][1]<<end)
            t=lin(a,x)^lin(b,(x+D)%(1<<n)) if i%3 else rng.getrandbits(r)
            out=sorted(strip(n,a,b,t,D,s,w,extra,r,[0,0],cut=l))
            ref=[]
            for low,high in extra:
                base=low|(high<<end)
                for j in range(1<<w):
                    x=base|(j<<s)
                    if lin(a,x)^lin(b,(x+D)%(1<<n))==t:
                        ref.append(x)
            assert out==sorted(ref)
            cases+=1;points+=len(extra)*(1<<w)
    return cases,points


def coarse_packing():
    checked=0
    for r in range(3,8):
        for s in range(1,r):
            for ell in range(s+1):
                for k in [1,3,7,(1<<r)-1]:
                    L=min(2,r)
                    owner,adj,tag=packing(k,r,s,L,ell)
                    for y in range(1<<r):
                        near=adj[owner[tag(y)]]
                        for j in range(-(1<<L),1+(1<<L)):
                            assert owner[tag(y+k*j)] in near
                            checked+=1
    return checked


def growing():
    rng=Random(0xc164)
    cube_points=good=rare=0
    for T in (2,8,16,32,64,128):
        n=64*T;N=1<<n;mask=N-1;a,b=shifts(n)
        rho=(1-1/(2*2**(113/128)-1))/2
        c=round((rho*n-20*T)/2)
        for sign in (-1,1):
            L,top,U,high=signed_mask(n,c,sign)
            z=rng.getrandbits(n)&~U
            if sign==-1:z=(z&~1)|(1^((z>>a)&1))
            g=((mask^U)-2*z)&mask
            for e in sorted({0,c,L,L+T,n-b-top}):
                k1=(sign+(((rng.getrandbits(e)|int(e>0))<<(n-e))))&mask
                ph=(U&((1<<e)-1))|high
                fixed=z|(rng.getrandbits(n)&ph)
                remaining=U&~ph
                s=max(L,e)
                variable=band(0,c)|band(s,top)
                wl,wh=mix(fixed,n,k1,1),mix(fixed+g,n,k1,1)
                bl,bh=wl&~variable,wh&~variable
                for h in (n,n//2,15*T):
                    q=rng.getrandbits(h)|1
                    k2=(q+(rng.getrandbits(L)<<(n-L)))&mask
                    w=min(n-s,(q*((1<<(top-s))-1)).bit_length())
                    for _ in range(8):
                        u=fixed|(rng.getrandbits(n)&remaining)
                        xx=mix(u,n,k1,1);yy=mix(u+g,n,k1,1)
                        assert xx&~variable==bl and yy&~variable==bh
                        assert xx&variable==yy&variable and (bh-bl)%(1<<top)==0
                        x=k2*xx&mask;y=k2*yy&mask
                        assert (y-x)&mask==k2*(bh-bl)&mask
                        base=k2*(bl+(xx%(1<<c)))&mask
                        assert (x-base)&mask==(q*(xx&band(s,top)))&mask
                        if w<n-s:
                            assert ((x-base)&mask)<(1<<(s+w))
                        cube_points+=1
        h=6*T;p=(219*T+h)//4;r=p-b;L=(37*T+3*h)//4
        g=rng.getrandbits(n)&~(band(0,r)|band(a,a+r))
        g|=(rng.getrandbits(h)|1)|((rng.getrandbits(h)|1)<<a)
        k1=rng.getrandbits(n)|1
        low=(1<<r)-1
        for i in range(100):
            u=rng.getrandbits(n)
            if i%3==0:u|=(1<<L)-1
            if i%3==1:u|=((1<<L)-1)<<a
            if bad(u,n,g,r,L):
                rare+=1;continue
            other=(u+g)&mask
            v=(u^(u>>a))&low
            vh=(other^(other>>a))&low
            j=vh-v
            assert abs(j)<1<<L
            y=k1*v&low;yh=k1*vh&low
            s0=n-2*b;e0=p-2*b
            assert (yh-y-k1*j)%(1<<e0)==0
            q=((yh>>s0)-(y>>s0))*(1<<s0)-k1*j
            dist=min(q%(1<<r),(-q)%(1<<r))
            assert dist<=1<<s0
            good+=1
    return cube_points,good,rare

def signed_phases():
    from collections import defaultdict
    from structure import f2rank, physical, parameters
    checked=words=0
    for n in [*range(12,25),64]:
        nmask=(1<<n)-1
        for kind in ('prod','alt'):
            d=round(n*(1-1/(2*2**(113/128)-1))/2)
            a,b,g=parameters(n,kind)
            base,free,_=physical(n,kind,d)
            bits=[1<<i for i in range(n) if free>>i&1][:12]
            rng=Random(n+ord(kind[0]))
            e=max(2,n//8)
            for sign in (-1,1):
                k1=(sign+((rng.getrandbits(e)|1)<<(n-e)))&nmask
                k2=rng.getrandbits(n)|1
                ends=((1<<e)-1)|band(n-e,n)
                groups=defaultdict(list)
                def valuation(v):
                    return (v&-v).bit_length()-1 if v else n
                for j in range(1<<len(bits)):
                    u=base|lin(bits,j)
                    v0=u^(u>>a);h=(u+g)&nmask;v1=h^(h>>a)
                    key=(v0&ends,valuation(v0),valuation(v1)) if sign==-1 else (v0&ends,)
                    w0=mix(u,n,k1,1);w1=mix(h,n,k1,1)
                    groups[key].append((w0,w1))
                for pairs in groups.values():
                    wbase,wother=pairs[0]
                    C=wbase^wother
                    assert all(x^y==C for x,y in pairs)
                    rank=f2rank((x^wbase)&C&((1<<(n-1))-1) for x,_ in pairs)
                    diffs={((y-x)*k2)&nmask for x,y in pairs}
                    assert len(diffs)==1<<rank and all(valuation(v)==valuation(C) for v in diffs)
                    words+=len(pairs);checked+=1
    return checked,words

def original_minor():
    # Full rank observation constructed by killing the stated containing affine space.
    count=0
    for scale,k in [(1,2),(1,4),(2,8),(4,16)]:
        n=64*scale; B=1<<k; mask=(1<<n)-1
        rho=(1-1/(2*2**(113/128)-1))/2
        cc=max(0,round((rho*n-20*scale)/2))
        s,top,U=saddle(n,cc);G=mask^U
        a,b=shifts(n)
        ell=(B//3)|1
        rng=Random(n+k)
        q=(B-1)*B+ell+(rng.getrandbits(n//2-2*k)<<(2*k))
        q|=1<<(n//2-1)
        f=scale; end=s+2*k+f+n//2; j=s+2*k-1
        D=mix(G,n,1,q)
        assert D%(1<<top)==0 and s+2*k+f<=b and (end-s)+(end-top)+1<=n
        # Choose constant rows explicitly from bit relations. The varying row is x_j.
        constants=[(1<<i,0) for i in range(s)]+[(0,1<<i) for i in range(s)]
        constants += [(1<<i,1<<i) for i in range(s,top)]
        constants += [(1<<i,0) for i in range(end,n)]
        high=D>>end
        flip=(high^((high+1)%(1<<(n-end)))) if end<n else 0
        if flip:
            pivot=(flip&-flip).bit_length()-1
            constants += [(0,(1<<(end+i))|(((flip>>i)&1)<<(end+pivot))) for i in range(n-end) if i!=pivot]
        assert len(constants)>=n-1
        rows=constants[:n-1]+[(1<<j,0)]
        from structure import f2rank
        assert f2rank([a|(b<<n) for a,b in rows])==n
        t0=sum(((v&D).bit_count()%2)<<i for i,(_,v) in enumerate(rows))
        pairs=product(range(B),range(B),range(1<<f)) if k<=4 else ((rng.randrange(B),rng.randrange(B),rng.randrange(1<<f)) for _ in range(1024))
        for x,y,z in pairs:
            raw=(x+B*y+B*B*z)<<s
            xl=mix(raw,n,1,q);xr=mix(raw+G,n,1,q)
            t=sum((((v&xl).bit_count()+(w&xr).bit_count())%2)<<i for i,(v,w) in enumerate(rows))
            key=(q*x//B+ell*y)%B>=B//2
            assert t==t0^(int(key)<<(n-1))
            count+=1
    return count


def factored_groups():
    checked=0
    for k in range(1,5):
        n=64;s=10;B=1<<k;a,b=shifts(n);j=s+2*k-1
        G=invshift(invshift(1<<(n-1),b,n),a,n)
        q=(0x94d049bb133111eb&~(B*B-1))|B|1
        words={}
        for x,y in product(range(B),repeat=2):
            u=(x+B*y)<<s
            xl,xr=mix(u,n,1,q),mix(u+G,n,1,q)
            words[x,y]=xl^xr^((xl>>j)&1)
        for ternary in product(range(3),repeat=2*k):
            # 2 is a free bit. Each record describes a separate coordinate-subcube group.
            def matches(x,pattern):
                return all(v==2 or ((x>>i)&1)==v for i,v in enumerate(pattern))
            actual={v for (x,y),v in words.items() if matches(x,ternary[:k]) and matches(y,ternary[k:])}
            carries={0}
            for i in range(k):
                exact={c+x+y for c in carries for x,y in product((0,1),repeat=2)
                       if ternary[i] in (2,x) and ternary[i+k] in (2,y)}
                carries={t//2 for t in exact}
            found={(1<<(n-1))^(t%2) for t in exact}
            assert found==actual
            checked+=1
    return checked

def special():
    count=0
    for n,ss,ww in [(12,0,12),(64,25,15)]:
        a=[1<<i for i in range(n)]
        out=sorted(strip(n,a,a,0,0,ss,ww,[(0,0)],n,[0,0]))
        assert out==[i<<ss for i in range(1<<ww)]
        count+=len(out)
    return count


def dilated():
    tap=0xd1b54a32d192ed03
    count=0
    from structure import f2rank
    for T in (1,2,4,8,16,32):
        n=64*T;a,b=shifts(n);s=10*T;k=T;B=1<<k;j=s+2*k-1
        q=sum(((tap>>i)&1)<<(i*T) for i in range(64))
        assert q%(B*B)==B+1
        G=invshift(invshift(1<<(n-1),b,n),a,n)
        rng=Random(n)
        pairs=product(range(B),repeat=2) if T<=8 else ((rng.randrange(B),rng.randrange(B)) for _ in range(1024))
        rows=[0]*B if T<=8 else []
        for x,y in pairs:
            raw=(x+B*y)<<s
            xl,xr=mix(raw,n,1,q),mix(raw+G,n,1,q)
            syn=xl^xr^((xl>>j)&1)
            bit=int((x+y)%B>=B//2)
            assert syn==(1<<(n-1))^bit
            if rows:
                rows[x]|=bit<<y
            count+=1
        if rows:
            assert len(set(rows))==B and f2rank(rows)==B//2+1
    return count

def rates():
    rho=(1-1/(2*2**(113/128)-1))/2
    c=(64*rho-20)/2;d=64*rho
    for h in (15,32,64):
        base=max(c, (min(57,20+c+h)+min(37-c,h)-64+2*c)/3)
        print('saddle',h,format(base/d,'.12f'),format((base+c)/d,'.12f'),sep=',')
    for theta in (.555,.638):
        print('first_multiplier',theta,format(min(10-c,7+1.5*(theta*d-10-4*c/3)),'.12f'),sep=',')
    print('spread',format((34-d)/d,'.12f'),sep=',')
    for h in (0,3,6,7):
        print('stride',h,(219+h)/4,(37+3*h)/4,sep=',')


if __name__=='__main__':
    print('dyadic',*dyadic(),sep=',',flush=True)
    print('affine_dyadic_blocks',*affine_blocks(),sep=',',flush=True)
    print('strip_sections',*strips(),sep=',',flush=True)
    print('zero_difference_answers',special(),sep=',',flush=True)
    print('packing_links',coarse_packing(),sep=',',flush=True)
    print('dilated_full_target_vertices',dilated(),sep=',',flush=True)
    print('interleaved_group_masks',factored_groups(),sep=',',flush=True)
    print('saddle_full_target_group_vertices',original_minor(),sep=',',flush=True)
    print('signed_affine_phases',*signed_phases(),sep=',',flush=True)
    print('growing_points',*growing(),sep=',',flush=True)
    rates()
