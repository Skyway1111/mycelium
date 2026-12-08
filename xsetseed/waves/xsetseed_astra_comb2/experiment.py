import argparse
from collections import deque
from functools import lru_cache
import itertools
import json
import os
from pathlib import Path
import random
import resource
import subprocess
import struct
import sys
import time

ROOT = Path(__file__).resolve().parent
WAY = ROOT.parent / 'xsetseed_astra_way2'
G, K1, K2 = 0x9e3779b97f4a7c15, 0xbf58476d1ce4e5b9, 0x94d049bb133111eb

def pair(u,n):
    m=(1<<n)-1
    a,b=(30*n+32)//64,(27*n+32)//64
    def f(x):
        y=(x^(x>>a))*K1&m
        return (y^(y>>b))*K2&m
    return f(u)|(f((u+G)&m)<<n)

def independent(words):
    piv={}
    for z in words:
        w=z
        while w:
            p=w.bit_length()-1
            if p not in piv:
                piv[p]=w
                yield z
                break
            w^=piv[p]

def reduce_rows(rows,columns):
    rows=list(rows)
    k=0
    for p in columns:
        j=next((j for j in range(k,len(rows)) if rows[j]>>p&1),None)
        if j is None: continue
        rows[k],rows[j]=rows[j],rows[k]
        for j in range(len(rows)):
            if j!=k and rows[j]>>p&1: rows[j]^=rows[k]
        k+=1
        if k==len(rows): break
    return rows

@lru_cache(None)
def instance(n,trial):
    if trial==0:
        # Reproduce Way 2 even for its unpublished intermediate widths.
        rng=random.Random(4938971+100*n)
        halves=[]
        for _ in range(2):
            while True:
                h=[rng.getrandbits(n) for _ in range(n)]
                if len(list(independent(h)))==n: break
            halves.append(h)
        rows=[l|(h<<n) for l,h in zip(*halves)]
    else:
        # Sample from all full-row-rank matrices, including singular halves.
        rng=random.Random(0xCADA1+n*331+trial)
        while True:
            rows=[rng.getrandbits(2*n) for _ in range(n)]
            if len(list(independent(rows)))==n: break
    return rows,rng.getrandbits(n)

@lru_cache(None)
def bases(n,trial):
    rows,_=instance(n,trial)
    rr=reduce_rows(rows,range(2*n))
    if (n,trial)==(64,0):
        light=[int(s,16) for s in json.loads((WAY/'light_basis64.json').read_text())]
    else:
        # Random information sets, 1- and 2-row combinations. No optimality assumed.
        rng=random.Random(3400+n+trial)
        bag=set(rr); pos=list(range(2*n))
        for _ in range(100):
            rng.shuffle(pos)
            b=reduce_rows(rr,pos)
            bag.update(b)
            bag.update(x^y for x,y in itertools.combinations(b,2))
        light=list(itertools.islice(independent(sorted(bag,key=lambda x:(x.bit_count(),x))),n))
    assert len(light)==n and len(list(independent(rr+light)))==n
    return rr,light

class Circuit:
    def __init__(self):
        self.count=1; self.cnf=[[1]]; self.xors=[]
    def var(self):
        self.count+=1
        return self.count
    def word(self,n):
        return [self.var() for _ in range(n)]
    def parity(self,lits,rhs=False):
        xs=set()
        for v in lits:
            rhs ^= (v<0) ^ (abs(v)==1)
            if abs(v)!=1: xs.symmetric_difference_update([abs(v)])
        if xs: self.xors.append((sorted(xs),int(rhs)))
        elif rhs: self.cnf.append([])
    def xor(self,lits):
        simple=[v for v in lits if abs(v)!=1]
        flip=sum(v==1 for v in lits)&1
        if not simple: return 1 if flip else -1
        if len(simple)==1: return -simple[0] if flip else simple[0]
        z=self.var(); self.parity([z,*lits]); return z
    def clause(self,*lits):
        s=set(lits)
        if 1 not in s and not any(-x in s for x in s):
            self.cnf.append(sorted(s-{-1},key=abs))
    def maj(self,a,b,c):
        for x,y,z in [(a,b,c),(b,c,a),(c,a,b)]:
            if x==y: return x
            if x==-y: return z
        z=self.var()
        for x,y in [(a,b),(b,c),(a,c)]:
            self.clause(-x,-y,z); self.clause(x,y,-z)
        return z
    def add(self,A,B,target=None):
        out=[]; carry=-1; hist=[]
        for i,(a,b) in enumerate(zip(A,B)):
            hist.append(carry)
            if target is None: out.append(self.xor([a,b,carry]))
            else: self.parity([a,b,carry,target[i]])
            if i+1<len(A): carry=self.maj(a,b,carry)
        return out,hist
    def mul(self,A,k):
        cols=[deque(A[i-j] for j in range(i+1) if k>>j&1) for i in range(len(A))]
        out=[]
        for i,col in enumerate(cols):
            while len(col)>1:
                g=[col.popleft() for _ in range(min(3,len(col)))]
                col.append(self.xor(g))
                if i+1<len(A):
                    cols[i+1].append(self.maj(*(g+[-1]*(3-len(g)))))
            out.append(col[0])
        return out
    def shift(self,A,s):
        return [self.xor([v,A[i+s]]) if i+s<len(A) else v for i,v in enumerate(A)]
    def equal(self,A,B):
        for a,b in zip(A,B):self.parity([a,b])
    def interval(self,word,lo,hi):
        # (Inclusive) allowed cyclic interval; exclude disjoint aligned prefix blocks.
        n=len(word); top=1<<n;lo%=top;hi%=top
        gaps=[(hi+1,lo)] if hi<lo else [(0,lo),(hi+1,top)]
        for low,end in gaps:
            while low<end:
                k=min((end-low).bit_length()-1,(low&-low).bit_length()-1 if low else n)
                self.clause(*[-word[j] if low>>j&1 else word[j] for j in range(k,n)])
                low+=1<<k

def target_word(n,trial,target):
    if target=='uniform':
        return random.Random(1394031+71*n+113*trial).getrandbits(2*n)
    return pair(instance(n,trial)[1],n)

def const(k,n):return [1 if k>>i&1 else -1 for i in range(n)]

def make(n,trial,basis,extra,fixed=0,values=0,target="planted"):
    c=Circuit(); a,b=(30*n+32)//64,(27*n+32)//64
    g=const(G,n)
    ik1,ik2=pow(K1,-1,1<<n),pow(K2,-1,1<<n)
    def undo(word,shift):return [c.xor(word[j::shift]) for j in range(n)]
    if extra in ('center','backward'):
        if extra=='backward':
            x,xh=c.word(n),c.word(n)
            w,wh=c.mul(x,ik2),c.mul(xh,ik2)
            y,yh=undo(w,b),undo(wh,b)
        else:
            y,yh=c.word(n),c.word(n)
            w,wh=c.shift(y,b),c.shift(yh,b)
            x,xh=c.mul(w,K2),c.mul(wh,K2)
        v,vh=c.mul(y,ik1),c.mul(yh,ik1)
        u,h=undo(v,a),undo(vh,a)
        _,cg=c.add(u,g,h)
    else:
        u=c.word(n)
        h,cg=c.add(u,g)
        v=c.shift(u,a); vh=c.shift(h,a)
        y=c.mul(v,K1); yh=c.mul(vh,K1)
        w=c.shift(y,b); wh=c.shift(yh,b)
        if extra=='meet':
            x,xh=c.word(n),c.word(n)
            c.equal(w,c.mul(x,ik2));c.equal(wh,c.mul(xh,ik2))
        else:
            x=c.mul(w,K2); xh=c.mul(wh,K2)
    if 'inverse' in extra:
        for dst,src,k in [(w,x,K2),(wh,xh,K2),(v,y,K1),(vh,yh,K1)]:
            c.equal(dst,c.mul(src,pow(k,-1,1<<n)))
    if 'carry' in extra:
        d=c.word(n); r=c.word(n)
        bound=2*((1<<(n-a))-1)
        c.interval(d,G-bound,G+bound)
        _,cd=c.add(v,d,vh)
        dy=c.mul(d,K1)
        _,cy=c.add(y,dy,yh)
        _,cr=c.add(w,r,wh)
        if extra=='carryinterval':
            e=c.word(n)
            c.add(dy,e,r)
            radius=2*((1<<(n-b))-1)
            c.interval(e,-radius,radius)
        # Lane j holds carries into j,j+s,j+2s; tied boundaries implement wrap across lanes.
        for shift,offset,ci,delta,co in [(a,g,cg,d,cd),(b,dy,cy,r,cr)]:
            for i in range(n):
                lits=[offset[i],ci[i],delta[i],co[i]]
                if i+shift<n:lits.extend([offset[i+shift],ci[i+shift]])
                c.parity(lits)
        c.lanes=[(a,[u,h,v,vh,g,d,cg,cd]),(b,[y,yh,w,wh,dy,r,cy,cr])]
        c.observed=x+xh
        dx=c.mul(r,K2)
        c.add(x,dx,xh)
    rows,seed=instance(n,trial); z=target_word(n,trial,target)
    if basis=='raw': use=rows
    elif basis=='rref':use=reduce_rows(rows,range(2*n))
    else:
        rr,light=bases(n,trial)
        if basis in ('stern','sternhybrid'):
            assert n==64
            light=json.loads((ROOT/'stern64.json').read_text())[trial]['words']
        use=light if basis in ('light','stern') else [*rr,*light]
    c.observation_start=len(c.xors)
    for row in use:
        c.parity([v for j,v in enumerate(x+xh) if row>>j&1],(row&z).bit_count()&1)
    for i in range(n):
        if fixed>>i&1:c.clause(u[i] if values>>i&1 else -u[i])
    order={'low':u,'high':u[::-1],'ymid':[y[i] for i in sorted(range(n),key=lambda k:abs(k-(n-1)/2))],
           'carry':[v for v in cg if abs(v)>1],'xh':xh,'none':[]}
    if 'carry' in extra:order['delta']=d
    return c,u,order,[row.bit_count() for row in use]

def cnf_parity(c,vs,b):
    # Merge pairs until at most three variables remain, then forbid wrong parities.
    q=deque(vs)
    def gate(inputs,rhs):
        for values in itertools.product((0,1),repeat=len(inputs)):
            if sum(values)%2 != rhs:c.clause(*[-v if b else v for v,b in zip(inputs,values)])
    while len(q)>3:
        x,y=q.popleft(),q.popleft();z=c.var();gate([x,y,z],0);q.append(z)
    gate(q,b)

def solve(args):
    n,t=args.n,args.trial
    m=(1<<n)-1
    fixed=values=0
    if args.free is not None:
        bits=(list(range(args.free)) if args.slice=='low' else
              list(range(n-args.free,n)) if args.slice=='high' else
              random.Random(80+n+t).sample(range(n),args.free))
        fixed=m^sum(1<<i for i in bits)
        source=instance(n,t)[1] if args.sample<0 else random.Random(919+n*1709+args.sample).getrandbits(n)
        values=source&fixed
    start=time.perf_counter()
    c,u,orders,weights=make(n,t,args.basis,args.extra,fixed,values,args.target)
    native=args.backend in ('native','lookahead','nativeaudit')
    branch=orders[args.branch][:args.depth]
    assert native or len(branch)==args.depth
    defs=dict(n=n,trial=t,target=args.target,basis=args.basis,extra=args.extra,backend=args.backend,branch=args.branch,depth=args.depth,cap=args.cap,
              free=args.free,slice=args.slice,sample=args.sample,fixed=fixed,values=values,weights=weights,vars=c.count,clauses=len(c.cnf),xors=len(c.xors))
    if args.extra in ('wordcut','cover'):
        assert fixed==0 and n<=30
        rr,plant=instance(n,t);z=target_word(n,t,args.target)
        free=min(n,10 if n<24 else 12)
        query='\n'.join([f'{n} {free}',*(f'{r&m} {r>>n} {(z&r).bit_count()&1}' for r in rr)])
        positive=args.extra=='cover'
        wc=subprocess.run([ROOT/'wordcut',*(['open'] if positive else [])],input=query.encode(),capture_output=True,check=True)
        info=json.loads(wc.stderr)
        assert info['cut_blocked']+info['cut_open']==1<<(n-free)
        assert len(wc.stdout)==8*info['cut_open' if positive else 'cut_blocked']
        selectors=[]
        for fixed_mask,term in struct.iter_unpack('=II',wc.stdout):
            mask_bits=[i for i in range(n) if fixed_mask>>i&1]
            if positive:
                sel=c.var();selectors.append(sel)
                c.cnf.extend([[-sel,u[i] if term>>i&1 else -u[i]] for i in mask_bits])
            else:
                c.cnf.append([-u[i] if term>>i&1 else u[i] for i in mask_bits])
        if positive:c.cnf.append(selectors)
        defs.update(info,clauses=len(c.cnf),vars=c.count)
    if args.backend.startswith('up-'):
        assert 'carry' in args.extra
        for vs,b in c.xors[:c.observation_start]:cnf_parity(c,vs,b)
        defs.update(cnf_vars=c.count,cnf_clauses=len(c.cnf))
        lines=[f'{n} {c.count} {len(c.cnf)}',*[' '.join(map(str,[len(cl),*cl])) for cl in c.cnf], ' '.join(map(str,u))]
        for shift,words in c.lanes:lines.extend([str(shift),*[' '.join(map(str,w)) for w in words]])
        lines.append(' '.join(map(str,c.observed)))
        rr,_=instance(n,t);z=target_word(n,t,args.target)
        lines.extend(f'{row&m} {row>>n} {(row&z).bit_count()&1}' for row in rr)
        build=time.perf_counter()-start
        proc=subprocess.run([ROOT/'ipasir',args.backend,str(args.cap)],input='\n'.join(lines)+'\n',text=True,capture_output=True)
        if proc.returncode:raise RuntimeError((proc.returncode,proc.stdout[-1000:],proc.stderr[-1000:]))
        result=json.loads(proc.stdout)
    elif args.backend=='cadical':
        from pysat.solvers import Cadical195
        for vs,b in c.xors:cnf_parity(c,vs,b)
        defs.update(cnf_vars=c.count,cnf_clauses=len(c.cnf))
        assert not branch
        with Cadical195(bootstrap_with=c.cnf) as s:
            build=time.perf_counter()-start
            start=time.perf_counter();cpu=time.process_time();ans=[]
            # CaDiCaL 1.9.5 PySAT exposes conflict budgets; time is checked between chunks.
            while time.process_time()-cpu<args.cap:
                s.conf_budget(2500); sat=s.solve_limited()
                if sat is False:break
                if sat is None:continue
                model=s.get_model()
                v=sum((model[x-1]>0)<<i for i,x in enumerate(u));ans.append(v)
                s.add_clause([-x if v>>i&1 else x for i,x in enumerate(u)])
            else:sat=None
            result=dict(**s.accum_stats(),seconds=time.perf_counter()-start,cpu=time.process_time()-cpu,complete=sat is False,solutions=ans,
                        rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    else:
        lines=[f'{n} {c.count} {len(c.cnf)} {len(c.xors)} {args.depth}']
        lines+=[' '.join(map(str,[len(cl),*cl])) for cl in c.cnf]
        lines+=[' '.join(map(str,[len(vs),b,*vs])) for vs,b in c.xors]
        lines+=[' '.join(map(str,u))]
        if native:
            for shift,words in c.lanes:
                lines+=[str(shift),*[' '.join(map(str,w)) for w in words]]
            lines+=[' '.join(map(str,c.observed))]
            rows,plant=instance(n,t)
            planted=target_word(n,t,args.target)
            lines.extend(f'{row&m} {row>>n} {(row&planted).bit_count()&1}' for row in rows)
            groups=([orders[args.branch]] if args.branch!='none' else [orders[k] for k in ('low','high','ymid','carry','xh','delta')])
            lines.extend([str(len(groups)),*[' '.join(map(str,[len(g),*g])) for g in groups]])
        else:
            lines+=[' '.join(map(str,branch))]
        data='\n'.join(lines)+'\n'
        build=time.perf_counter()-start
        p=subprocess.run([str(ROOT/('native' if native else 'cms')),args.backend,str(args.cap)],input=data,text=True,capture_output=True)
        if p.returncode:raise RuntimeError((p.returncode,p.stdout[-500:],p.stderr[-1500:]))
        if args.backend in ('verbose','nogverbose','wideverbose','nativeaudit','defaultverbose'):(ROOT/f'{args.backend}_{n}_{t}_{args.basis}_{args.extra}.log').write_text(p.stdout)
        result=json.loads(next(l for l in p.stdout.splitlines() if l.startswith('{')))
    rows,seed=instance(n,t)
    expected=target_word(n,t,args.target)
    sols=result['solutions']
    assert len(sols)==len(set(sols))
    for v in sols:
        assert v&fixed==values and all(((pair(v,n)^expected)&r).bit_count()%2==0 for r in rows)
    if result['complete'] and args.target=='planted' and seed&fixed==values:assert seed in sols
    ref=None
    if result['complete'] and (n-fixed.bit_count())<=26:
        inp='\n'.join([f'{n} 0 {fixed} {values}',*(f'{r&m} {r>>n} {(r&expected).bit_count()&1}' for r in rows)])
        ref=sorted(map(int,subprocess.check_output([ROOT/'oracle'],input=inp,text=True).split()))
        assert sorted(sols)==ref,(ref,sols)
    return dict(**defs,build=build,oracle=ref,**result)

def parser():
    p=argparse.ArgumentParser()
    p.add_argument('n',type=int);p.add_argument('trial',type=int)
    for name,default in [('basis','rref'),('extra','base'),('backend','default'),('branch','none'),('slice','low'),('target','planted')]:p.add_argument('--'+name,default=default)
    p.add_argument('--depth',type=int,default=0);p.add_argument('--free',type=int);p.add_argument('--sample',type=int,default=-1)
    p.add_argument('--cap',type=float,default=30)
    p.add_argument('--out',type=Path)
    return p

if __name__=='__main__':
    opts=parser().parse_args()
    result=json.dumps(solve(opts))
    if opts.out:
        tmp=opts.out.with_suffix('.tmp')
        tmp.write_text(result+'\n')
        tmp.replace(opts.out)
    else:print(result)
