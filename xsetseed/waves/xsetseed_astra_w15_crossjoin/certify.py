"""Finite certificates and full physical tile comparisons, with fixed random seeds."""
import argparse
from array import array
from itertools import product
from random import Random

def mask(n): return (1 << n)-1

def bits(x):
    while x:
        v=x&-x
        yield v.bit_length()-1
        x ^= v

def subs(m):
    x=0
    while True:
        yield x
        x=(x-m)&m
        if x==0: break

def undo(x,b):
    while x>>b:
        x ^= x>>b
        b *= 2
    return x

def mix(x,k,d,n,a,b):
    x &= mask(n)
    y=(x^(x>>a))*k & mask(n)
    return (y^(y>>b))*d & mask(n)

def near(x,m): return min(x%m,-x%m)

class Packed:
    def __init__(self,m,step,noise,rays):
        self.q,self.step=m//step,step
        q=self.q
        c=(noise+step-1)//step+2
        def footprint(t):
            vals={0}
            for v,r in rays:
                line={i*v%m for i in range(-t*r,t*r+1)}
                vals={(x+y)%m for x in vals for y in line}
            out=set()
            for z in vals:
                lo=-((t*c*step-z)//step); hi=(z+t*c*step)//step
                out.update(i%q for i in range(lo,hi+1))
            return out
        d2,d5=footprint(2),footprint(5)
        self.owner=array('i',[-1])*q
        centers=[]
        for i in range(q):
            if self.owner[i]>=0: continue
            centers.append(i)
            for v in d2:
                j=(i+v)%q
                if self.owner[j]<0: self.owner[j]=i
        cs=set(centers); self.neighbors={}
        for i in centers:
            if len(cs)<=len(d5): ns={j for j in cs if (j-i)%q in d5}
            else: ns={(i+v)%q for v in d5 if (i+v)%q in cs}
            self.neighbors[i]=ns
    def address(self,v): return self.owner[(v//self.step)%self.q]

def supports(S,n,hs):
    return sum(1<<j for j in bits(S) if any(0<=j+h<n and not (S>>(j+h)&1) for h in hs))

def circuit(n,S,known,a,b,hi,p,forward):
    """Exterior solutions of a*x + 2^p*hi*x = b*w with carries reset after holes."""
    xc=supports(S,n,a) | ((S & mask(n-p)) if hi else 0)
    wc=supports(S,n,b)
    cap=sum(map(abs,a.values()))+sum(map(abs,b.values()))+1
    ext=mask(n)^S; result=set()
    for xg,wg in product(subs(xc),subs(wc)):
        states={(xg | (known if forward else 0),wg | (0 if forward else known),0)}
        last=-1
        for j in bits(ext):
            if j!=last+1: states={(x,w,c) for x,w,_ in states for c in range(-cap,cap+1)}
            nxt=set()
            for x,w,c in states:
                v=c+(((hi*x)>>(j-p))&1 if j>=p else 0)
                v+=sum(s*((x>>(j-h))&1) for h,s in a.items() if 0<h<=j)
                v-=sum(s*((w>>(j-h))&1) for h,s in b.items() if 0<h<=j)
                if forward:
                    v+=a[0]*((x>>j)&1); bit=v&1
                    nxt.add((x,w|(bit<<j),(v-b[0]*bit)//2))
                else:
                    v-=b[0]*((w>>j)&1); bit=v&1
                    nxt.add((x|(bit<<j),w,(v+a[0]*bit)//2))
            states=nxt; last=j
        result.update((w if forward else x)&ext for x,w,_ in states)
    return result

def xor_cut(n,S,known,b,forward):
    ext=mask(n)^S; out=set()
    for g in subs(supports(S,n,[-b])):
        if not forward:
            u=known|g; out.add((u^(u>>b))&ext)
        else:
            y=g
            for j in reversed(list(bits(ext))): y |= (((known>>j)^(y>>(j+b)))&1)<<j
            out.add(y&ext)
    return out

def cut_test(n,rng):
    b=(27*n+32)//64; pos=min(4,n//5)
    S=(3<<pos)|(3<<(pos+b)); ext=mask(n)^S
    sums=lambda a:sum(s*(1<<h) for h,s in a.items())
    checks=edges=0
    for reverse,tail in [(False,False),(True,False),(False,True)]:
        a,bp=({0:1,2:-1,b:1},{0:1}) if not reverse else ({0:1},{0:1,2:-1,b:1})
        p=2*b if tail else n
        hi=rng.getrandbits(n-p)
        J=(sums(a)+(hi<<p))*pow(sums(bp),-1,1<<n)&mask(n)
        x0=rng.getrandbits(n)&ext
        ws=circuit(n,S,x0,a,bp,hi,p,True)
        yy=set().union(*(xor_cut(n,S,w,b,True) for w in ws))
        for z in subs(S):
            assert undo(J*(x0|z)&mask(n),b)&ext in yy
            checks+=1
        # Reverse edges include both true transitions and overgenerated transitions.
        for y in sorted(yy)[::max(1,len(yy)//8)]:
            assert any(x0 in circuit(n,S,w,a,bp,hi,p,False) for w in xor_cut(n,S,y,b,False))
            edges+=1
    return checks,edges

from bisect import bisect_left

class Thick:
    def __init__(self,n,g,l,delta,H,R,J,I,G):
        self.n,self.b,self.a=n,(27*n+32)//64,(30*n+32)//64
        self.l,self.d,self.s=l,delta,n-2*self.b-delta
        self.L,self.Q,self.H,self.R=l+g,H*H,H,R
        self.I,self.J,self.G=I,J,G
        self.m,self.P=1<<(n-delta),1<<n
        self.W=2*mask(n-self.a)
        b,s,L=self.b,self.s,self.L
        assert 0<=delta<=L<=b and s>=0
        self.B,self.D=1<<b,1<<L
        self.j=max(0,s+L-b)
        self.erased=(mask(L)<<s)|mask(self.j)
        self.S=(mask(l)<<s)|(mask(l)<<(s+b))|(mask(delta)<<(n-delta))
        v=mask(l); self.orad=(1+abs(H))*v; self.carry=self.Q+abs(H)+1
        self.sma=self.carry+self.Q*mask(delta)
        u=(1+abs(H))*abs(R)*v+self.carry
        cnt=self.B//self.D; c=self.Q+u//self.B+2; pad=u//(self.Q*self.D)+3
        self.betas=sorted({(i*self.B//(self.Q*self.D)+j)%cnt
                           for i in range(-c,c+1) for j in range(-pad,pad+1)})
        # Exact independent query. Keep the long ray sorted and search circular arcs.
        self.long=sorted({(self.Q*I*(z<<s))%self.m for z in range(-mask(L),mask(L)+1)})
        rad_z,rad_c=2*self.orad,2*self.sma
        if H==1 and R>0:
            # 0 <= R*u < B, so the lower-limb wrap is zero or one.
            rad_z,rad_c=2*v,1+2*mask(delta)
        vv=[(self.Q*I,mask(self.j)),(I*(1<<(s+b))*R,rad_z),
            (I*(1<<(s+b)),rad_c)]
        self.offsets={0}
        for coef,rad in vv:
            vals={coef*j%self.m for j in range(-rad,rad+1)}
            self.offsets={(x+y)%self.m for x in self.offsets for y in vals}

    def good(self,z):
        for off in self.offsets:
            u=(z-off)%self.m
            i=bisect_left(self.long,u)
            if min(near(u-self.long[i%len(self.long)],self.m),
                   near(u-self.long[i-1],self.m))<=self.Q*self.W: return True
        return False

    def split(self,w):
        return (w>>self.s)&mask(self.b),(w>>(self.s+self.b))&mask(self.b)

    def anchor(self,x0,beta):
        w=self.J*x0%self.P; limbs=self.split(w)
        slots=[((v//self.D+i)*self.D)%self.B for v,i in zip(limbs,beta)]
        q=self.s+self.b
        synth=(w&mask(self.s))|(slots[0]<<self.s)|(slots[1]<<q)
        return (undo(synth,self.b)&mask(q)&~self.erased)|(limbs[1]<<q)

    def actual(self,x,x0):
        return tuple((a//self.D-b//self.D)%(self.B//self.D)
                     for a,b in zip(self.split(self.J*x),self.split(self.J*x0)))

    def audit_word(self,x,beta):
        x0=x&~self.S; t=self.actual(x,x0)
        assert all(z in self.betas for z in t)
        w=self.J*x%self.P; lo,up=self.split(w); l0,u0=self.split(self.J*x0)
        s,b,Q,R,H=self.s,self.b,self.Q,self.R,self.H
        u=(x>>s)&mask(self.l); v=(x>>(s+b))&mask(self.l)
        num=Q*(lo-l0)+R*H*u
        assert num%self.B==0
        c=num//self.B
        assert abs(c)<=self.carry and (Q*(up-u0)+R*(u+H*v)+c)%self.B==0
        fake=w
        for j,(old,adj,truth) in enumerate(zip((lo,up),beta,t)):
            new=(old+self.D*(adj-truth))%self.B
            fake ^= (old^new)<<(s+j*b)
        y=undo(fake,b)%self.m; anchor=self.anchor(x0,beta)
        assert ((y^anchor)&mask(s+b)&~self.erased)==0
        top=(y>>(s+b))-self.split(fake)[1]
        assert abs(top)<=mask(self.d)
        upper=-R*(u+H*v)-c+Q*top+Q*self.D*(beta[1]-t[1])
        assert (Q*(y-anchor)-Q*((y^anchor)&self.erased)-(upper<<(s+b)))%self.m==0

def thick_test(n,rng):
    a,b=(30*n+32)//64,(27*n+32)//64
    g=max(1,(14*n+32)//64)
    delta=max(0,(a-4*(3*b-n)+3*g+3)//7)
    l=max(1,(a+3*(3*b-n)-4*g+3)//7)
    P=1<<n; B=1<<b
    ghosts=slices=checked=seeds=live=deterministic=0
    for H in [1,-3]:
        R=(1<<g)-1 if H==1 else -((1<<(g-1))|1|rng.getrandbits(g-1))
        J=(R*pow(B-H,-1,B*B)%(B*B))|(rng.getrandbits(n-2*b)<<(2*b))
        I=rng.getrandbits(n)|1; G=rng.getrandbits(n)
        c=Thick(n,g,l,delta,H,R,J,I,G)
        for _ in range(50):
            x=rng.getrandbits(n)
            for beta in [c.actual(x,x&~c.S),tuple(rng.choice(c.betas) for _ in range(2))]:
                c.audit_word(x,beta); ghosts+=1
        pi=list(range(n)); rng.shuffle(pi)
        perm=lambda x:sum(1<<pi[j] for j in bits(x))
        k1,k2=pow(I,-1,P),pow(J,-1,P)
        F=lambda z:mix(z,k1,k2,n,a,b)
        inv=lambda x:undo(I*undo(J*x%P,b)%P,a)
        seed=rng.getrandbits(n); y=F(seed+G); target=F(seed)^perm(y)
        free=sum(1<<j for j in rng.sample(range(n),8))
        ref=set(); found=set()
        for z in subs(free):
            yy=(y&~free)|z; x=target^perm(yy)
            u=inv(x)
            if F(u+G)==yy: ref.add(u)
            ax=c.anchor(x&~c.S,c.actual(x,x&~c.S))
            ay=c.anchor(yy&~c.S,c.actual(yy,yy&~c.S))
            passed=c.good(c.Q*(I*(ay-ax)-G))
            exact=near(I*(undo(J*yy%P,b)-undo(J*x%P,b))-G,P)<=c.W
            live+=passed; deterministic+=exact
            assert not exact or passed
            if passed and F(u+G)==yy: found.add(u)
            checked+=1
        assert found==ref and seed in ref
        slices+=1; seeds+=len(ref)
    return slices,ghosts,checked,seeds,live,deterministic

def flats(n,k,rng):
    out=[0]
    for j in range(k):
        v=(1<<j)|(rng.getrandbits(n-k)<<k)
        out += [z^v for z in out]
    return out

def tile_test(n,rng):
    a,b=(30*n+32)//64,(27*n+32)//64
    k=n-2*b; s=n-k-2*b; N=1<<k
    P=1<<n; m=1<<(n-k); G=rng.getrandbits(n)
    W=2*mask(n-a); mf=1<<(s+b); binw=1<<(s+k)
    colors=max(2,1<<(a//4)); E=(mask(k)<<s)|(mask(k)<<(s+b))
    totals=[0]*5
    for gen in [True,False]:
        if gen:
            R=(1<<max(1,(24*n+32)//64))-1
            I=R*pow((1<<b)-1,-1,1<<(2*b))%(1<<(2*b))
        else:
            r=rng.getrandbits(max(1,(9*n+32)//64))|1
            cc=rng.getrandbits(max(1,(9*n+32)//64)); I=(cc<<b)+r
        I|=rng.getrandbits(n-2*b)<<(2*b)
        J=rng.getrandbits(n)|1; K=pow(I,-1,P)
        L0=rng.getrandbits(n); u=undo(I*undo(J*L0%P,b)%P,a)
        H0=mix(u+G,K,pow(J,-1,P),n,a,b)
        L=[L0^x for x in flats(n,k,rng)]; H=[H0^x for x in flats(n,k,rng)]
        center=lambda x:undo(J*x%m,b)&~E
        coarseL=[I*center(x)%m for x in L]; coarseH=[(I*center(x)-G)%m for x in H]
        binlist=[center(x)%mf//binw for x in L]; occ=sorted(set(binlist))
        per=max(1,(len(occ)+colors-2)//(colors-1))
        color={x:i//per for i,x in enumerate(occ)}; right=[]
        for x in H:
            h=(center(x)-K*G)%mf
            right.append({color[z] for z in [h//binw,((h+((N-1)<<s))%mf)//binw] if z in color})
        if gen:
            A=W+((N-1)<<s)*abs(R)
            cell=Packed(m,1<<(n-a),A,[(I<<s,2*(N-1))])
            preL=[cell.address(x) for x in coarseL]; preH=[cell.address(x) for x in coarseH]
        else:
            radius=W+((N-1)<<s)*(abs(r)+(1<<b)*(abs(cc)+abs(r)))
        hits=same=pc=pf=0
        for i,x0 in enumerate(L):
            for j,y0 in enumerate(H):
                yl=undo(J*(x0^(j<<(n-k)))%P,b); yh=undo(J*(y0^(i<<(n-k)))%P,b)
                exact=near(I*(yh-yl)-G,P)<=W
                eq=color.get(yl%mf//binw,-1)==color.get((yh-K*G)%mf//binw,-1)
                assert color[binlist[i]]==color[yl%mf//binw]
                fp=color[binlist[i]] in right[j]
                cp=preH[j] in cell.neighbors[preL[i]] if gen else near(coarseH[j]-coarseL[i],m)<=radius
                assert (not exact or cp) and (not eq or fp)
                hits+=exact; same+=eq; pc+=cp; pf+=fp
        assert hits>0
        totals=[a+b for a,b in zip(totals,(N*N,hits,same,pc,pf))]
    return totals

def tables(n,rng):
    b=(27*n+32)//64; P=1<<n; I=rng.getrandbits(n)|1
    wl,wh=min(3,b),min(4,b); count=0
    for _ in range(8):
        low=[rng.getrandbits(n-w) for w in (wl,wh)]
        base=[undo(x,b) for x in low]
        expected=sorted(I*(undo(low[1]|(h<<(n-wh)),b)-undo(low[0]|(l<<(n-wl)),b))%P
                        for h in range(1<<wh) for l in range(1<<wl))
        sums=[0]; offset=I*(base[1]-base[0])
        for pos in range(n-max(wl,wh),n):
            weights=[]
            for j,w in enumerate((wl,wh)):
                if pos<n-w: continue
                weight=I*sum((-1 if base[j]>>t&1 else 1)<<t for t in range(pos,-1,-b))
                weights.append(weight%P)
                if j==0:offset-=weight
            weights.sort()
            if len(weights)==1: opts=[0,weights[0]]
            elif weights[0]==weights[1]:
                v=weights[0]; opts=[0,v,v,2*v]
            else: opts=[0,*weights,sum(weights)]
            sums=[x+y for x in sums for y in opts]
        assert sorted((x+offset)%P for x in sums)==expected
        count+=len(sums)
    return count

def native_sweep():
    n,a,b=64,30,27; B=1<<b; P=1<<n
    rng=Random(151151)
    print('g,ell,delta,R,raw_pairs,coarse_pass,deterministic_hits,seed_hits')
    for g in [8,10,12,14]:
        l=(a-g)//4 if 3*g<=38 else (81-4*g)//7
        d=0 if 3*g<=38 else (-38+3*g+3)//7
        R=rng.getrandbits(g-1)|(1<<(g-1))|1
        J=(R*pow(B-1,-1,B*B)%(B*B))|(rng.getrandbits(10)<<54)
        I=rng.getrandbits(n)|1; G=rng.getrandbits(n)
        c=Thick(n,g,l,d,1,R,J,I,G)
        k1,k2=pow(I,-1,P),pow(J,-1,P)
        F=lambda u:mix(u,k1,k2,n,a,b)
        passes=hits=seeds=0
        for i in range(2048):
            u=rng.getrandbits(64); x=F(u)
            if i%128==0: y=F(u+G)
            elif i%128==1:
                e=rng.randrange(-c.W,c.W+1)
                target_phase=(I*undo(J*x%P,b)+G+e)%P
                target_y=k1*target_phase%P
                y=k2*(target_y^(target_y>>b))%P
            else: y=rng.getrandbits(64)
            al=c.anchor(x&~c.S,c.actual(x,x&~c.S)); ah=c.anchor(y&~c.S,c.actual(y,y&~c.S))
            keep=c.good(I*(ah-al)-G)
            exact=near(I*(undo(J*y%P,b)-undo(J*x%P,b))-G,P)<=c.W
            assert not exact or keep
            passes+=keep; hits+=exact; seeds+=F(u+G)==y
        assert hits>=32 and seeds>=16 and passes<2048
        print(g,l,d,R,2048,passes,hits,seeds,sep=',',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--sweep',action='store_true')
    parser.add_argument('widths',type=int,nargs='*',default=[*range(12,25),64])
    args=parser.parse_args()
    if args.sweep:
        native_sweep()
        raise SystemExit
    print('n,cut_completions,reverse_edges,chart_slices,ghosts,chart_pairs,chart_seeds,chart_pass,chart_intervals,tile_pairs,interval_hits,same_cell,interval_proposals,color_proposals,table_completions',flush=True)
    for n in args.widths:
        rng=Random(0x15a000+n)
        print(n,*cut_test(n,rng),*thick_test(n,rng),*tile_test(n,rng),tables(n,rng),sep=',',flush=True)
