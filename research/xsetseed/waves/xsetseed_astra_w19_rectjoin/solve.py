"""JSON whole-domain solver and native section verifier for low-word rectangle covers."""
import argparse
from collections import defaultdict
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'xsetseed_astra_w18_automaton_join'))
from check_reporter import grid
sys.path.insert(0,str(HERE.parent/'xsetseed_astra_w16_carryhulls'))
from solvers import Elim, invshift, lin, mix, shifts, unmix
from bounds import bits as nat_bits,logq
from covers import factor
from midpoint import TAU,cap_cost,normalization
from markers import minimum


def automatic(n,G):
    a,b=shifts(n)
    # Keep the first 2T bits available at every pass. A separate cut prices tail inputs.
    limit=n//32
    best_score=Fraction(0)
    quarter=Fraction(a,4)
    best=[(a//4,[])]
    def balanced(log_list,log_pairs):
        return min(n-2*b-limit, max(0,round((quarter+(log_list-log_pairs)/4))))
    # A long constant run can borrow one following column, or two when both
    # lanes change at its end. Short preceding runs guarantee disjointness.
    joint=[((G>>i)&1)|(((G>>(a+i))&1)<<1) for i in range(limit)]
    groups={};i=0;history=[]
    while i<limit:
        j=i+1
        while j<limit and joint[j]==joint[i]:j+=1
        r=j-i
        if 5<=r<=16 and len(history)>=2 and max(history[-2:])<=4 and j<limit:
            L=r+1+int((joint[j]^joint[i])==3)
            if i+L<=limit and L>=7:groups.setdefault(L,[]).append([i,L])
        history.append(r);i=j
    # Contiguous longer runs also supply stars when the iid isolation rule has no use.
    def score_groups(groups):
        factors=[];logs=[Fraction(0),Fraction(0)];log_pairs=Fraction(0)
        for L,spans in sorted(groups.items()):
            if L in TAU:
                d=len(spans);t=TAU[L]
                # floor(t*d - d^(2/3)) in the integer score scaled by five.
                v=d*d;lo=0;hi=d+1
                while lo+1<hi:
                    m=(lo+hi)//2
                    if m**3<=v:lo=m
                    else:hi=m
                slack=lo+(lo**3<v)
                threshold=(5*(t*d-slack))//1
                aa,bb=cap_cost(L)
                logs=[x+nat_bits(aa)[1]*d for x in logs]
                log_pairs+=nat_bits(bb)[1]*d
                factors.append(dict(kind='midpoint',blocks=spans,threshold=threshold))
            else:
                log_degree=logq(2*L-1+Fraction(2,1<<L))[1]
                for span in spans:
                    reverse=logs[0]<logs[1]
                    logs[0 if reverse else 1]+=log_degree
                    log_pairs+=log_degree-L
                    factors.append(dict(kind='stars',blocks=[span],reverse=reverse))
        g=balanced(max(logs),log_pairs)
        return min(g-quarter-max(logs),3*quarter-3*g-log_pairs),[(g,factors)]
    if groups:
        gain,passes=score_groups(groups)
        if gain>best_score:best_score=gain;best=passes
    spans=[];i=0
    while i+12<=limit:
        if all(joint[z]==joint[i] for z in range(i+1,i+11)):
            spans.append([i,12]);i+=12
        else:i+=1
    if spans:
        gain,passes=score_groups({12:spans})
        if gain>best_score:best_score=gain;best=passes
    for L in TAU:
        spans=[];h=0;size=1<<L
        while h+L<=limit:
            try:normalization((G>>h)%size,(G>>(a+h))%size,L)
            except ValueError:h+=1
            else:spans.append([h,L]);h+=L
        if spans:
            gain,passes=score_groups({L:spans})
            if gain>best_score:best_score=gain;best=passes
    # Inspect all alignments of each qualifying repeated marker pattern.
    from math import comb
    for L in (8,9,10,11,12):
        size=1<<L;groups={}
        for h in range(limit-L+1):
            s,t=(G>>h)%size,(G>>(a+h))%size
            z=minimum(L,s,t)[0]
            if z**5<size**2:groups.setdefault((h%L,z),[]).append([h,L])
        for (_,D),spans in groups.items():
            d=len(spans)//2
            if not d:continue
            # Explicit constant rational parameters for the L=10 alternating theorem.
            r=Fraction(D**5,size**2)
            z=(2+r)/3
            tau,sigma=(Fraction(171,250),Fraction(1,5)) if L==10 and D==11 else (
                (1+z)/2,(1-z)/(2*(1+z)))
            k=max(1,int(tau*2*d/size));s=max(1,int(sigma*k))
            if k>d:continue
            # Greedy set cover has at most (1+ln universe)/theta selectors.
            upper=logq(comb(d,s))[1]
            logc=min(upper,logq(2+d)[1]+upper-logq(comb(k,s))[0])
            qlog=logq(D)[1]-L; al=max(Fraction(0),logc+s*(1+qlog)); bp=2*s*qlog
            prob=Fraction(2,size)
            if Fraction(k-1,d)>=prob:continue
            x=Fraction(k-1,d)
            kl=(x*logq(x/prob)[0] if x else 0)+(1-x)*logq((1-x)/(1-prob))[0]
            bg=balanced(0,-d*kl);gg=balanced(al,bp)
            gain=min(gg-quarter-al,3*quarter-3*gg-bp,bg-quarter,3*quarter-3*bg+d*kl)
            if gain>best_score:
                best_score=gain
                def task(mode,cut):
                    return cut,[dict(kind='markers',blocks=spans[:2*d],threshold=k,picks=s,mode=mode,twins=True)]
                best=[task('typical',gg),task('left-tail',bg),task('right-tail',bg)]
    return best


def prepare(n,k1,G,g,specs):
    if not 0<=g<n: raise ValueError('cut must lie in [0,n)')
    a,_=shifts(n); visible,axes=grid(n,g,k1)
    used=0; factors=[]
    for item in specs:
        for h,w in item['blocks']:
            if h<0 or w<1 or h+w>n-a or (visible+1)&((1<<(h+w))-1):
                # Trailing visible ones are the reliably known bits of v.
                raise ValueError('block outside known raw prefix')
            bits=((1<<w)-1)<<h
            if used&bits:raise ValueError('blocks overlap')
            used|=bits
        factors.append(factor(G,a,item))
    return visible,axes,factors


def native(n,g,bits,seed,kind,G,k1,k2,prepared,rows=()):
    visible,axes,factors=prepared
    with NamedTemporaryFile(mode='w',dir=HERE,suffix='.case') as f:
        print(n,g,bits,seed,kind,G,k1,k2,visible,len(axes),file=f)
        for axis in axes:print(*axis,file=f)
        print(len(factors),file=f)
        for spans,tables in factors:
            print(len(spans),*(x for span in spans for x in span),file=f)
            for table in tables:
                for values in table:print(len(values),*values,file=f)
        for row in rows:print(*row,file=f)
        f.flush()
        out=subprocess.check_output([str(HERE/'join'),f.name],text=True)
    return list(map(int,out.split())) if kind=='file' else out.strip()


def prefix(n,k1,k2,G,rows,g,prepared):
    visible,axes,factors=prepared
    N=1<<n; p=n-g;mod=1<<p;mask=mod-1;a,b=shifts(n)
    cols=[[sum(((row[side]>>i)&1)<<j for j,row in enumerate(rows))
           for i in range(n)] for side in (0,1)]
    target=sum(row[2]<<j for j,row in enumerate(rows))
    elim=Elim(cols[0][p:]+cols[1][p:])
    i1,i2=pow(k1,-1,N),pow(k2,-1,N)
    def tags(x,side):
        raw=(invshift(x*i2&mask,b,n)&visible)*i1
        center=raw-(G if side else 0)
        cell=tuple(((q*center)&mask)>>s for q,s in axes)
        key,aff=elim.reduce(lin(cols[side],x)^(0 if side else target))
        options=[]
        for spans,tables in factors:
            index=off=0
            for h,w in spans:
                index|=((raw>>h)% (1<<w))<<off;off+=w
            options.append(tables[side][index])
        return cell,key,aff,product(*options)
    posts=defaultdict(list)
    for x in range(mod):
        cell,key,aff,labels=tags(x,0)
        for label in labels:posts[cell,key,label].append((x,aff))
    found=set()
    for y in range(mod):
        cell,key,aff,labels=tags(y,1)
        nb=[sorted({(i+k)%((mask>>s)+1) for k in (-1,0,1)}) for i,(_,s) in zip(cell,axes)]
        for label in labels:
            for c in product(*nb):
                for x,left in posts.get((c,key,label),()):
                    for hi in elim.lifts(left^aff):
                        u=unmix(x|((hi% (1<<g))<<p),n,k1,k2)
                        if mix(u+G,n,k1,k2)==(y|((hi>>g)<<p)):found.add(u)
    return sorted(found)


def solve(spec,python=False):
    n=spec['n'];N=1<<n;k1,k2,G=(spec[k]%N for k in ('K1','K2','G'));rows=spec['rows']
    if n<8 or not (k1&k2&1) or len(rows)!=n or any(not(0<=x<N and 0<=y<N and t in (0,1)) for x,y,t in rows):
        raise ValueError('invalid width, multipliers or observations')
    if len(Elim([x|(y<<n) for x,y,_ in rows]).pivots)!=n:raise ValueError('matrix lacks full rank')
    if 'cut' in spec:
        factors=spec.get('factors',[])
        if any(f.get('mode','all')!='all' for f in factors):
            raise ValueError('a supplied marker factor must cover both tails')
        passes=[(spec['cut'],factors)]
    else:passes=automatic(n,G)
    found=set()
    for g,items in passes:
        prepared=prepare(n,k1,G,g,items)
        native_ok=n<=64 and g<=20 and all(sum(w for _,w in spans)<=25 for spans,_ in prepared[2])
        if native_ok and not python and (HERE/'join').is_file():
            found.update(native(n,g,n,0,'file',G,k1,k2,prepared,rows))
        else:found.update(prefix(n,k1,k2,G,rows,g,prepared))
    return sorted(found)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('instance',nargs='?',type=Path)
    cli.add_argument('--python',action='store_true')
    args=cli.parse_args()
    print(json.dumps(solve(json.loads(args.instance.read_text()) if args.instance else json.load(sys.stdin),args.python)))
