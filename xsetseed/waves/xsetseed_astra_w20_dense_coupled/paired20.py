"""Three cyclic constraints on a physical paired-chain trace."""
from common import Elim, gray, inverse_mixer, lin, mix, shifts
from saddle import high_pieces


def report(n,d,p,k1,k2,G,base,free,left,right,target,counts,z=None):
    a,b=shifts(n)
    N=1<<n
    s=n-a+d
    m=n-s
    q=s-b
    H=q+p
    eta=(k2%(1<<p)-1).bit_length()
    k=k2%(1<<p)
    g,h=max(q-p,0),max(p-q,0)
    j0=min(eta,max(p-b,0))
    assert m+eta<=min(p,b) and H<=n
    inv=pow(k2,-1,N)
    V=k2>>p
    D=(V*inv)<<h
    loword=free&-free
    fixed=loword.bit_length()-1
    back=q-b
    # When rounding puts q below b, skip the first -back copied positions.
    # Using the old two keys in that case gives the same asymptotic theorem.
    available=max(0,min(m,fixed-back,p-back)) if back>=0 else 0
    def plan(L,z,v,u):
        j=min(L,z)
        f=min(available,j)
        shared=max(g+max(0,j-h),back+f if f else 0)
        prefix=max(g,back+f if f and k!=1 else 0,
                   back+max(v,u) if v or u else 0,g+max(0,v-h))
        names=2*z+2*min(z,L+eta)+shared-prefix-2*v-2*u
        return max(names+prefix+u+eta+j0,2*(prefix+u+eta),2*j0,
                   2*(L+n-H+2*eta-z-j-f+int(f>0)))
    requested=z
    both=N|1
    ybase=k1*(base^(base>>a))&(N-1)
    invert=inverse_mixer(n,k1,k2)
    for L in range(1,m+1):
        cuts=((i,v,u) for i in range(n-H+1)
              if (requested is None or i==requested) and g+min(i,L)<=q
              for v in range(min(i,L,available)+1) for u in range(min(i,L,available)+1))
        z,pack,upper=min(cuts,key=lambda cut:plan(L,*cut))
        U=pow(k,-1,1<<z)
        width=L+eta
        j=min(z,L)
        ell=min(j,available)
        sw=max(0,j-h)
        packed=min(pack,ell)
        highpacked=min(upper,ell)
        prefix=max(g,back+ell if ell and k!=1 else 0,back+max(packed,highpacked) if packed or highpacked else 0,
                   g+max(0,packed-h))
        shared=max(g+sw,back+ell if ell else 0)
        assert shared<=q
        # A full carry run at the word boundary permits either value of its last bit.
        tops=((1<<(L-1))-1,(1<<L)-1) if L==m and ell==L else ((1<<(L-1))-1,)
        for top in tops:
            gamma=((ybase>>back)^top)&((1<<ell)-1) if ell else 0
            masks=((1<<j)-1,(1<<z)-1,(1<<ell)-1)
            # The three residues occupy separate integer fields.
            def observe(word):
                return lin(left,word&(N-1))^lin(right,(word>>n)&(N-1))
            named=[]
            for i in range(packed,min(z,width)):
                v=1<<i
                named.extend(((v<<q,v,V*U*v,-v),(N*v<<q,v,-V*U*v,v)))
            for i in range(highpacked,z):
                named.extend(((1<<(H+i),0,-(1<<i),0),(N<<(H+i),0,1<<i,0)))
            for i in range(prefix,shared):
                bit=1<<i
                wcoef=0
                if ell and back<=i<back+ell:
                    sign=-1 if gamma>>(i-back)&1 else 1
                    wcoef=2*k*sign*(1<<(i-back))
                named.append((both*bit,-2*D*(bit>>g),0,wcoef))
            dirs=[both<<i for i in range(shared,q)]
            for lo,hi in ((q+min(z,width),q+width),(H+z,n)):
                dirs.extend(v<<i for i in range(lo,hi) for v in (1,N))
            block=[]
            for P in range(1<<prefix):
                C0=(D*(P% (1<<g))>>g)+D*(P>>g)
                W=((inv*P>>(back if ell else 0))^gamma)&masks[2] if ell else 0
                for c in range(k+int(g>0)):
                    pm=(1<<packed)-1
                    ldig=(k*W+C0+c)&pm
                    rdig=(k*(pm-(W&pm))+C0+c)&pm
                    word=both*P|(c<<(2*n))|((ldig|N*rdig)<<q)
                    block.append((word,ldig+rdig-2*(C0+c),V*U*(ldig-rdig),
                                  rdig-ldig+2*k*W,W))
            for eps in (-1,0,1):
                for origin,more,up,opts in high_pieces(n,q+width,s,H,k,eps):
                    counts[0]+=1
                    freecols=dirs+more
                    elim=Elim([observe(v) for v in freecols])
                    target_key,code0=elim.reduce(target^observe(origin))
                    want=(-k,up+V*((1<<(s-q))+U*(eps<<width)),k*((1<<L)-1))
                    def project(row):
                        word,*res=row
                        synd,code=elim.reduce(observe(word))
                        return word,tuple(res),synd,code
                    bits=list(map(project,named))
                    def first_options():
                        pm=(1<<highpacked)-1
                        for word,sm,di,physical,W in block:
                            delta=(1<<L)-1-2*W
                            jump=up+V*((1<<(s-q))+delta)
                            for top_left in range(1<<highpacked):
                                top_right=(top_left+jump)&pm
                                yield (word|((top_left|N*top_right)<<H),sm,
                                       di+top_right-top_left,physical)
                    halves=(first_options(),[(v,0,0,0) for v,_,_ in opts])
                    sizes=[(len(block)-1).bit_length()+highpacked,(len(halves[1])-1).bit_length()]
                    cut=min(len(bits),max(0,(len(bits)+sizes[1]-sizes[0])//2))
                    def records(bits,options):
                        for option in options:
                            word,res,synd,code=project(option)
                            state=0
                            for step in range(1<<len(bits)):
                                if step:
                                    flip=step&-step
                                    v,weights,key,c=bits[flip.bit_length()-1]
                                    state^=flip
                                    sign=1 if state&flip else -1
                                    word,synd,code=word^v,synd^key,code^c
                                    res=tuple(x+sign*y for x,y in zip(res,weights))
                                yield word,res,synd,code
                    index={}
                    for word,res,synd,c in records(bits[:cut],halves[0]):
                        key=(synd^target_key,)+tuple((a-b)&mask for a,b,mask in zip(want,res,masks))
                        index.setdefault(key,[]).append((word,c^code0))
                        counts[1]+=1
                    kernel=[lin(freecols,v) for v in elim.kernel]
                    for word,res,synd,c in records(bits[cut:],halves[1]):
                        counts[1]+=1
                        key=(synd,)+tuple(a&mask for a,mask in zip(res,masks))
                        for w,cc in index.get(key,()):
                            pair=origin^word^w^lin(freecols,c^cc)
                            for _,change in gray(kernel):
                                counts[2]+=1
                                out=pair^change
                                x,y=out&(N-1),(out>>n)&(N-1)
                                u=invert(x)
                                if u&~free!=base or mix(u+G,n,k1,k2)!=y:
                                    continue
                                yl=k1*(u^(u>>a))&(N-1)
                                if (((yl^((yl+(1<<s))%N))>>s).bit_length()!=L or
                                    (ell and ((yl>>s)^top)&masks[2])):
                                    continue
                                wl=yl^(yl>>b)
                                low=wl% (1<<q)
                                if out>>(2*n)!=(k2*low>>q)-((V*low<<h)>>g):
                                    continue
                                delta=(1<<L)-1-2*((wl>>q)% (1<<L))
                                xm,ym=(v>>q&((1<<width)-1) for v in (x,y))
                                if k*delta==ym-xm+(eps<<width):
                                    yield u
