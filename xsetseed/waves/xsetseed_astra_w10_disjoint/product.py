"""Exact join factoring independent cleared digits on a complete physical product tile."""
import argparse
import json
import subprocess
from fractions import Fraction as F
from itertools import product
from math import ceil, floor
from random import Random
from investigate import K1, ROOT, geometry, rank, unshift
from geometry import inverse, lll
from structured import Tile


class Product:
    report=Tile.report
    def __init__(self,n,k,u):
        self.n,self.k,self.u=n,k,0  # the transducer here sees only the two mask bands
        self.P,self.N=1<<n,1<<k
        b=(27*n+32)//64
        self.I=pow(K1,-1,self.P); self.J=pow(1+(1<<(n-k)),-1,self.P)
        self.h=min(k,n-2*b); self.c=k-self.h
        self.s1=n-k-b; self.s2=max(0,n-k-2*b); self.m=self.P//self.N
        self.W=2*((1<<(n-(30*n+32)//64))-1)
        self.digits=1<<u; self.step=1<<(self.s1+k)
        self.letters=[[0] for _ in range(k)]
        # Put independent choices near both ends of the common band, including its top bit.
        order=[]
        for i in range(self.c,k):
            v=k-1-(i-self.c)//2 if (i-self.c)%2==0 else self.c+(i-self.c)//2
            order.append(v)
        order+=list(range(self.c)); available=k-u
        for pos in order:
            if available>=2 and pos>=self.c: self.letters[pos]=[0,1,2,3]; available-=2
            elif available: self.letters[pos]=[0,3] if pos>=self.c else [0,1]; available-=1
        assert not available
        self.labels=[]; raw=[]
        for i in range(self.N//self.digits):
            z=i; row=[]; a=d=0
            for j,alpha in enumerate(self.letters):
                v=alpha[z%len(alpha)]; z//=len(alpha); row.append(v)
                a|=(v&1)<<j
                if j>=self.c: d|=(v>>1)<<(j-self.c)
            self.labels.append(tuple(row)); raw.append((a<<self.s1)+(d<<self.s2))
        self.words=[]
        for digit in range(self.digits):
            for y in raw:
                y+=digit*self.step; self.words.append(y^(y>>b))
        self.widths=[self.W,self.N-1,(1<<self.h)-1]
        lattice=[[self.m,0,0],[self.I*(1<<self.s1)%self.m,1,0],[self.I*(1<<self.s2)%self.m,0,1]]
        reduced=lll([[F(x,w) for x,w in zip(row,self.widths)] for row in lattice]); self.inv=inverse(reduced)
        self.basis=[[int(x*w) for x,w in zip(row,self.widths)] for row in reduced]
        self.radius=[sum(abs(t) for t in col) for col in zip(*self.inv)]

    def tuples(self,stride,du):
        offset=self.I*du*self.step-stride; residue=offset%self.m
        center=[-F(residue,self.W)*x for x in self.inv[0]]
        box=[range(ceil(t-r),floor(t+r)+1) for t,r in zip(center,self.radius)]
        checked=0; aliases=[]
        for coeff in product(*box):
            checked+=1
            e,x,y=[v+sum(a*b for a,b in zip(col,coeff)) for col,v in zip(zip(*self.basis),(residue,0,0))]
            if abs(e)>self.W or abs(x)>=self.N or abs(y)>=1<<self.h: continue
            raw=offset+self.I*((x<<self.s1)+(y<<self.s2)); assert (e-raw)%self.m==0
            top=(e-raw)//self.m*pow(self.I,-1,self.N)%self.N
            aliases.append((top,x,y))
        return aliases,checked

    def audit(self,stride,name):
        N,H=self.N,self.digits; L=N//H; out=set()
        entries=nodes=aliases=box_points=peak=0
        for du in range(1-H,H):
            tup,count=self.tuples(stride,du); aliases+=len(tup); box_points+=count; peak=max(peak,len(tup))
            if not tup: continue
            low,ec,nc=self.report(tup,range(L),range(L)); entries+=ec; nodes+=nc
            for edge in low:
                l,r=divmod(edge,L)
                for a in range(max(0,-du),min(H,H-du)):
                    out.add((a*L+l)*N+(a+du)*L+r)
        cmd=[self.n,self.k,self.I,self.J,stride,N,*self.words,N,*self.words]
        oracle=subprocess.run([ROOT/'.tiles','oracle'],input=' '.join(map(str,cmd)).encode(),capture_output=True,check=True).stdout
        assert len(out)==sum(oracle) and all(oracle[i] for i in out),(self.k,name)
        print(json.dumps(dict(n=self.n,k=self.k,cleared_values=H,mask_words=L,stride=name,G=stride,
             ell=str(geometry(self.n,self.k,self.I)[3]),box_points=box_points,aliases=aliases,peak=peak,
             entries=entries,visits=nodes,pairs=N*N,edges=len(out)),separators=(',',':')),flush=True)


def audit(n,k):
    tile=Product(n,k,min(2,k-1)); rng=Random(5510+n+k); N=1<<k
    def value(i,t):
        raw=tile.words[i]*tile.J%tile.m | t*tile.m
        return tile.I*unshift(raw,(27*n+32)//64)%tile.P
    for name,l,r,tl,tr,err in [('boundary',0,N-1,1,N-2,tile.W),('interior',N//2,1,0,N//3,1)]:
        tile.audit((value(r,tr)-value(l,tl)+err)%tile.P,name)
    tile.audit(rng.randrange(tile.P),'random')


def whole(n):
    k=max(2,(10*n+32)//64); t=Product(n,k,min(2,k-1)); N=t.N; H=t.digits; L=N//H
    P=t.P; b=(27*n+32)//64; a=(30*n+32)//64; rng=Random(99341+n)
    def mix(x):
        x%=P; y=pow(t.I,-1,P)*(x^(x>>a))%P
        return pow(t.J,-1,P)*(y^(y>>b))%P
    def undo(x): return unshift(t.I*unshift(t.J*x%P,b)%P,a)
    def raw(y): return y^(y>>b)
    ys=[unshift(x,b) for x in t.words]; basis=[ys[1<<i] for i in range(k)]; rest=[]
    for i in range(n-k):
        if rank(basis+rest+[1<<i])>len(basis)+len(rest): rest.append(1<<i)
    assert len(rest)==n-2*k
    span=[0]
    for v in rest: span.extend([x^v for x in span])
    stride=rng.randrange(P); seed=rng.randrange(P); base=[mix(seed),mix(seed+stride)]
    baseY=[unshift(x%t.m,b) for x in base]; baseTop=[x//t.m for x in base]
    mask1=(N-1)<<t.s1; mask2=((1<<t.h)-1)<<t.s2; band=t.step*(H-1)
    clear=(t.m-1)&~(mask1|mask2|band)
    solution=set(); table={}; total=0
    for outer in span:
        z=[v^outer for v in baseY]; U=[(v&band)//t.step for v in z]
        shifts=[tuple(((v>>(t.s1+j))&1) | (2*((v>>(t.s2+j-t.c))&1) if j>=t.c else 0) for j in range(k)) for v in z]
        effective=(stride-t.I*((z[1]&clear)-(z[0]&clear)))%P
        for du in range(1-H,H):
            tuples,_=t.tuples(effective,du); edges,_,_=t.report(tuples,range(L),range(L),shifts)
            for edge in edges:
                l,r=divmod(edge,L)
                for u in range(max(0,-du),min(H,H-du)):
                    p=(u^U[0])*L+l; q=((u+du)^U[1])*L+r
                    xl=raw(z[0]^ys[p])|((baseTop[0]^q)*t.m)
                    xh=raw(z[1]^ys[q])|((baseTop[1]^p)*t.m)
                    total+=1; word=undo(xl)
                    if mix(word+stride)==xh: solution.add(word)
        for p,q in product(range(N),repeat=2):
            table[raw(z[0]^ys[p])|((baseTop[0]^q)*t.m)]=raw(z[1]^ys[q])|((baseTop[1]^p)*t.m)
    truth={i for i in range(P) if table[mix(i)]==mix(i+stride)}
    assert len(table)==P and seed in truth and truth==solution
    print(json.dumps(dict(n=n,k=k,tiles=len(span),existential=total,seeds=len(truth))))


if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('mode',choices=['gate','small','native','whole']); args=ap.parse_args()
    if args.mode=='gate': audit(14,2); whole(12)
    elif args.mode=='whole':
        for n in range(12,16): whole(n)
    elif args.mode=='small':
        for n in range(12,25): audit(n,max(2,(10*n+32)//64))
    else:
        for k in [9,10,11]: audit(64,k)
