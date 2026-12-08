"""Whole-list transducer on extended physical digit bands and a Q-denominator line."""
import argparse
import json
import subprocess
from functools import lru_cache
from random import Random
from investigate import ROOT, denominator, unshift


def ceildiv(x,y): return -(-x//y)


class Tile:
    def __init__(self,n,k,u,v):
        self.n,self.k,self.u,self.v=n,k,u,v
        self.P,self.N=1<<n,1<<k
        b=(27*n+32)//64
        self.h=min(k,n-2*b); self.c=k-self.h
        self.s1=n-k-b; self.s2=max(0,n-k-2*b)
        self.W=2*((1<<(n-(30*n+32)//64))-1)
        self.Q,r1,r2,self.I=denominator(n)
        B=1<<b
        self.p2=(self.Q*self.I-B*r2-r1)//(B*B)
        self.p1=B*self.p2+r2
        self.error=ceildiv(self.P*(1<<u)*(r1*B+B*r2+r1),B*B*self.Q)
        self.X=(1<<(k+u))-1
        self.E=2*(1<<self.c)*((1<<v)-1)+(1<<self.c)-1
        # Pivots: two independent letters on v positions, then matched bits;
        # high frozen mask positions pay for the v extra pivots and u cleared bits.
        self.letters=[]
        assert self.c+v<=k-u-v and k+u<=b
        for i in range(k):
            if self.c<=i<self.c+v: self.letters.append([0,1,2,3])
            elif i>=k-u-v: self.letters.append([0])
            elif i<self.c: self.letters.append([0,1])
            else: self.letters.append([0,3])
        self.letters.extend([[0,3] for _ in range(u)])
        self.labels=[]; self.words=[]; self.digits=[]
        for idx in range(self.N):
            z=idx; row=[]; a1=a2=upper=0
            for i,alpha in enumerate(self.letters):
                tag=alpha[z%len(alpha)]; z//=len(alpha); row.append(tag)
                if i>=k: upper|=(tag&1)<<(i-k)
                else:
                    a1|=(tag&1)<<i
                    if i>=self.c: a2|=(tag>>1)<<(i-self.c)
            assert not z
            zero=((a1+(upper<<k))<<self.s1) | ((a2+(upper<<self.h))<<self.s2)
            self.labels.append(tuple(row)); self.digits.append((a1,a2,upper))
            self.words.append(zero^(zero>>b))
        assert len(set(self.words))==self.N
        self.J=pow(1+(1<<(n-k)),-1,self.P)

    def physical(self,id,top):
        raw=(self.words[id]*self.J)%(self.P//self.N) | (top<<(self.n-self.k))
        return self.I*unshift(raw,(27*self.n+32)//64)%self.P

    def kernel(self):
        # Count every possible small difference that could invalidate uniqueness.
        q=self.Q; p=self.p1+self.p2
        count=0
        for de in range(-2*self.E,2*self.E+1):
            for dx in self.residues(-self.p2*de,p,2*self.X,q): count+=int(bool(de or dx))
        return count

    @staticmethod
    def residues(z,p,bound,q):
        if p%q==0: return range(-bound,bound+1) if z%q==0 else ()
        x=z*pow(p,-1,q)%q
        return range(x+q*ceildiv(-bound-x,q),bound+1,q)

    def recover(self,G):
        # Enumerating the entire rational interval also covers finite cases before separation.
        q=self.Q; mod=q*self.N; spread=(self.W+self.error)*mod
        tuples=set(); count=0
        for grid in range(ceildiv(G*mod-spread,self.P),(G*mod+spread)//self.P+1):
            z=grid%mod
            for de in range(-self.E,self.E+1):
                for dx in self.residues(z-self.p2*de,self.p1+self.p2,self.X,q):
                    if (de+dx)% (1<<self.c): continue
                    dy=(de+dx)>>self.c
                    if abs(dy)>=(1<<(self.h+self.u)): continue
                    dt=((z-(self.p1+self.p2)*dx-self.p2*de)//q)*pow(self.I,-1,self.N)%self.N
                    err=(self.I*((dt<<(self.n-self.k))+(dx<<self.s1)+(dy<<self.s2))-G)%self.P
                    count+=1
                    if min(err,self.P-err)<=self.W: tuples.add((dt,dx,dy))
        return sorted(tuples),count

    def report(self,tuples,left,right,offsets=None):
        # DAG on the right trie; identical suffix languages share their backward tables.
        # Leaf postings remain at the original prefixes, so equal input labels are allowed.
        postings={}
        for offset,idx in enumerate(right): postings.setdefault(self.labels[idx],[]).append(offset)
        k,c=self.k,self.c; D=k+self.u
        right_levels=[set() for _ in range(D+1)]
        for row in postings:
            for i in range(D+1): right_levels[i].add(row[:i])
        output=set(); entries=visits=0
        for dt,dx,dy in tuples:
            terminal=3<<(2*(dx<0)+4*(dy<0))
            @lru_cache(None)
            def one(i,a,b,s):
                if offsets is not None:
                    a^=offsets[0][i]; b^=offsets[1][i]
                if i<k:
                    choices=((l,l^(s&1)^((dt>>i)&1)) for l in (0,1))
                else: choices=[(0,0)]
                out=0
                for l,h in choices:
                    top=h-l-(s&1) if i<k else 0
                    x=(h^(b&1))-(l^(a&1))-((s>>1)&1)
                    y=(h^(b>>1))-(l^(a>>1))-(s>>2) if i>=c else 0
                    if (x&1)!=((dx>>i)&1) or (i>=c and (y&1)!=((dy>>(i-c))&1)): continue
                    out|=1<<((top<0)+2*(x<0)+4*(y<0))
                return out
            @lru_cache(None)
            def back(i,a,b,want):
                return sum(1<<s for s in range(8) if one(i,a,b,s)&want)
            levels=[{} for _ in range(D+1)]
            leaf=(terminal,); levels[D]={p:leaf for p in right_levels[D]}; entries+=1
            for i in range(D-1,-1,-1):
                alpha=self.letters[i]; same={}
                for prefix in right_levels[i]:
                    rows=[levels[i+1].get(prefix+(b,)) for b in alpha]
                    key=tuple(id(r) for r in rows)
                    if key not in same:
                        length=len(next(r for r in rows if r is not None))*len(alpha)
                        result=[0]*length
                        for b,row in zip(alpha,rows):
                            if row is None: continue
                            for digit,a in enumerate(alpha):
                                for suf,ss in enumerate(row): result[len(alpha)*suf+digit]|=back(i,a,b,ss)
                        same[key]=tuple(result); entries+=length
                    levels[i][prefix]=same[key]
            for lpos,idx in enumerate(left):
                row=self.labels[idx]
                def walk(i,prefix,states,suf):
                    nonlocal visits
                    visits+=1
                    table=levels[i].get(prefix)
                    if table is None or not (states&table[suf]): return
                    if i==D:
                        for rpos in postings[prefix]: output.add(lpos*len(right)+rpos)
                        return
                    for b in self.letters[i]:
                        dest=0
                        for s in range(8):
                            if states&(1<<s): dest|=one(i,row[i],b,s)
                        if dest: walk(i+1,prefix+(b,),dest,suf//len(self.letters[i]))
                walk(0,(),1,idx)
            one.cache_clear(); back.cache_clear()
        return output,entries,visits

    def check(self,strides,left,right,scope):
        for name,g in strides:
            tuples,checked=self.recover(g)
            output,entries,visits=self.report(tuples,left,right)
            raw=[self.n,self.k,self.I,self.J,g]
            for side in (left,right): raw.extend([len(side),*[self.words[i] for i in side]])
            oracle=subprocess.run([ROOT/'.tiles','oracle'],input=' '.join(map(str,raw)).encode(),capture_output=True,check=True).stdout
            assert len(output)==sum(oracle) and all(oracle[i] for i in output),(self.k,name)
            print(json.dumps(dict(n=self.n,k=self.k,u=self.u,v=self.v,scope=scope,stride=name,G=g,Q=self.Q,error=self.error,
                           kernel=self.kernel(),tuples=len(tuples),checked=checked,entries=entries,visits=visits,
                           pairs=len(oracle),edges=len(output)),separators=(',',':')),flush=True)


def audit(n,k,u,v,full):
    tile=Tile(n,k,u,v); rng=Random(7783+n+k); N=tile.N
    if full: left=right=list(range(N))
    else: left,right=[[rng.randrange(N) for _ in range(min(41,N)+3)] for _ in range(2)]
    li,ri=left[1],right[-2]
    strides=[]
    for name,t,s,noise in [('positive-boundary',N-1,0,tile.W),('negative-boundary',1,N-1,-tile.W),('interior',N//2,N//3,17)]:
        g=(tile.physical(ri,s)-tile.physical(li,t)+noise)%tile.P
        strides.append((name,g))
    strides.extend([('random',rng.randrange(tile.P)),('zero',0)])
    tile.check(strides,left,right,'full' if full else 'sample')


def line_certificate():
    # 2^61-1 is prime by the Lucas-Lehmer test with prime exponent 61.
    Q=(1<<61)-1; lucas=4
    for _ in range(59): lucas=(lucas*lucas-2)%Q
    assert lucas==0
    n,b=256,108; B=1<<b; P=1<<n; W=2*((1<<136)-1); u=v=4; rng=Random(529115)
    from math import gcd,isqrt
    for attempt in range(500):
        r1=rng.randrange(1,isqrt(Q),2); r2=rng.randrange(2,isqrt(Q),2)
        if gcd(r1,r2)!=1: continue
        I=(B*r2+r1)*pow(Q,-1,B*B)%(B*B)+B*B
        p2=(Q*I-B*r2-r1)//(B*B); p1=B*p2+r2
        error=ceildiv(P*(1<<u)*(r1*B+B*r2+r1),B*B*Q)
        worst=45; c=worst-(n-2*b); E=2*(1<<c)*((1<<v)-1)+(1<<c)-1; X=(1<<(worst+u))-1
        if not (p1+p2)%Q: continue
        invsum=pow(p1+p2,-1,Q)
        residues=(-p2*de*invsum%Q for de in range(1,2*E+1))
        if any(min(z,-z%Q)<=2*X for z in residues): continue
        assert 2*X<Q and 2*(W+error)*Q*(1<<worst)<P
        # Slices at all three cuts fit in the verified homogeneous rectangle.
        for k in [36,40,44,45]:
            print(json.dumps(dict(n=n,k=k,Q=Q,r1=r1,r2=r2,I=I,u=u,v=v,certified_k=worst,DE_checked=2*E,
                                  DX_bound=2*X,word_error=error,zero_kernel=True)))
        return
    raise RuntimeError('no transverse line in fixed sample')


if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('mode',choices=['gate','small','native','line']); args=ap.parse_args()
    if args.mode=='gate': audit(19,3,1,1,True); audit(64,9,1,1,False)
    elif args.mode=='line': line_certificate()
    elif args.mode=='small':
        for n in range(12,25):
            k=max(2,(10*n+32)//64); c=max(0,k-(n-2*((27*n+32)//64)))
            audit(n,k,1,int(k>=3+c),True)
    else:
        for k in [9,10,11]:
            for full in (False,True): audit(64,k,1,1,full)
