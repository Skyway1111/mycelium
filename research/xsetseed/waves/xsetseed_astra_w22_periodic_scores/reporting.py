"""Physical prefix reporting with finite scores, marginal bins, and fractional covers."""
from argparse import ArgumentParser
from collections import defaultdict
from fractions import Fraction as Q
from functools import cache
from itertools import product
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import subprocess
import numpy as np
from planner import HERE,PRICE,offers,choose,shifts,legacy
from graph import canonical,shear,relation
from proofs import PROB,DEN,ENT,law,log_counts,literal
from typed import UNIT
from geometry import grid,w19
from iid import dictionaries as prior_dictionaries,canonical_keys,STEP,SCORE_TICK,gray_cost
from cap_rates import PARAMS
from midpoint import cap_factor


def native(n,g,bits,seed,chart,G,k1,k2,plans,rows=()):
    binary=HERE/'tmp'/'native'
    if not binary.exists():
        from build import build
        build()
    with NamedTemporaryFile(mode='w',dir=HERE/'tmp') as case:
        print(n,g,bits,seed,chart,G,k1,k2,len(plans),file=case)
        for cut,(seen,axes,factors) in plans:
            print(cut,seen,len(axes),file=case)
            for e in axes:print(*e,file=case)
            print(len(factors),file=case)
            for spans,tables in factors:
                print(len(spans),*(i for span in spans for i in span),file=case)
                for side in tables:
                    for labels in side:print(len(labels),*labels,file=case)
        for r in rows:print(*r,file=case)
        case.flush();out=subprocess.check_output([str(binary),case.name],text=True)
    return sorted(map(int,out.split())) if chart=='file' else out.strip()


@cache
def model(kind,L,s,t):
    with np.load(HERE/'scores'/f'{kind}-{L}-{s}-{t}.npz') as f:
        U,V=f['U'].astype(np.int64),f['V'].astype(np.int64);pot=[f[k].astype(np.int64) for k in ('u','v')] if kind in ('typed','transport') else [np.zeros((0,len(U)),dtype=np.int64)]*2
    pot=[np.atleast_2d(x) for x in pot];G=relation(L,s,t);xs,ys=np.where(G);Z=U.shape[1];logs=log_counts(Z);rec=[]
    for i in range(0,len(xs),1024):
        x,y=xs[i:i+1024],ys[i:i+1024];A,B=U[x],V[y]
        if kind=='transport':
            z=np.exp2((A+B)*(5/DEN));z/=z.sum(1,keepdims=True);ideal=(PROB-Z)*z;floor=np.floor(ideal).astype(np.int64);P=floor+1;order=np.argsort(floor-ideal,axis=1)
            np.put_along_axis(P,order,np.take_along_axis(P,order,axis=1)+(np.arange(Z)<(PROB-P.sum(1))[:,None]),axis=1)
        else:P=law(A,B)
        a=(P*A).sum(1);b=(P*B).sum(1);H=(P*logs[P]).sum(1)
        for v,w,l,r,h in zip(x,y,a,b,H):rec.append((int(v),int(w),int(l),int(r),int(h)))
    return U,V,pot,rec


def word_digits(x,N,d):return [(x//(N**i))%N for i in range(d)]


def greedy(candidates,remaining,cost=None):
    chosen=[]
    while remaining:
        best=-1;numerator=0;denominator=1
        for i,(_,_,edges) in enumerate(candidates):
            hit=(edges&remaining).bit_count();v=1 if cost is None else cost[i]
            if hit*denominator>numerator*v:best=i;numerator=hit;denominator=v
        if best<0:return None
        a,b,e=candidates[best];chosen.append((a,b));remaining&=~e
    return chosen


def member_tables(rect,N):
    tables=[[[] for _ in range(N)] for _ in range(2)]
    for j,(a,b) in enumerate(rect):
        for side,items in enumerate((a,b)):
            for x in items:tables[side][int(x)].append(j)
    return tables


def cover_bin(left,right,masks,N):
    # Universe bit positions index only physical edges of this bin.
    xx=np.fromiter(masks,dtype=np.int64,count=len(masks))
    x=xx//N;y=xx%N;candidates=[]
    for a,b in zip(left,right):
        hit=np.flatnonzero(a[x]&b[y]);
        if len(hit):candidates.append((np.flatnonzero(a),np.flatnonzero(b),int.from_bytes(np.packbits(a[x]&b[y],bitorder='little').tobytes(),'little')))
    selected=greedy(candidates,(1<<len(x))-1)
    return None if selected is None else member_tables(selected,N)


@cache
def score_group(kind,L,s,t,d,price,formal=False):
    U,V,pot,rec=model(kind,L,s,t);N,Z=U.shape;size=N**d;digits=np.array([word_digits(i,N,d) for i in range(size)],dtype=np.int32)
    # A singleton block can use stronger finite thresholds; its finite overhead
    # disappears with growing batch size. Keep formal bins reachable for checks.
    if d==1 and not formal:
        all_edges={x*N+y:1 for x,y,*_ in rec};v,w=zip(*[(x,y) for x,y,*_ in rec]);threshold=min(int(x) for x in np.minimum(U[list(v)],V[list(w)]).max(1))
        tables=cover_bin(U.T>=threshold,V.T>=threshold,all_edges,N);assert tables is not None
        return [(Q(0),tables)]
    scale=PROB*DEN;bits=4;potbins=[(P[:,digits].sum(2)//UNIT).T for P in pot];groups=defaultdict(dict);tails=set()
    for edges in product(rec,repeat=d):
        x=sum(e[0]*N**i for i,e in enumerate(edges));y=sum(e[1]*N**i for i,e in enumerate(edges));lhs=tuple(map(int,potbins[0][x]));rhs=tuple(map(int,potbins[1][y]));side=(lhs,rhs)
        if any((a+b+2)*PRICE<d*price for a,b in zip(lhs,rhs)):tails.add(side);continue
        l=sum(e[2] for e in edges);r=sum(e[3] for e in edges);h=sum(e[4] for e in edges)
        if kind=='transport':kl=bits*5*l//scale;kr=bits*5*r//scale;kh=-(-bits*h//(PROB*ENT))
        else:kl=kr=bits*5*min(l,r)//scale;kh=0
        groups[side,kl,kr,kh][x*size+y]=1
    def sidebits(side,key):return np.all(potbins[side]==np.array(key,dtype=int),axis=1)
    def rect_for(side):return [(np.flatnonzero(sidebits(0,side[0])),np.flatnonzero(sidebits(1,side[1])))]
    result=[(Q(d*price,PRICE),member_tables(rect_for(side),size)) for side in sorted(tails)]
    centers=list(product(range(Z),repeat=d));score=[]
    for tab in (U,V):score.append(np.stack([sum(tab[digits[:,i],z] for i,z in enumerate(c)) for c in centers]))
    slack=1
    while slack**3<d**2:slack+=1
    for (side,l,r,h),edges in sorted(groups.items()):
        A=(bits*5*score[0]>=(l-bits*slack)*DEN)&sidebits(0,side[0]);B=(bits*5*score[1]>=(r-bits*slack)*DEN)&sidebits(1,side[1]);tables=cover_bin(A,B,edges,size)
        if tables is None:tables=member_tables(rect_for(side),size)
        if kind=='transport':
            # Using the upper entropy bin changes the ideal cut by O(1) per batch.
            shift=max(Q(2*max(l,r),5*bits),Q(8*(l+r)-5*h,20*bits),Q(0))
        else:shift=max(Q(0),Q(2*l,5*bits))
        result.append((shift,tables))
    return result


@cache
def literal_group(L,d):
    rect,obj,al,beta,den,_,_=literal(L);N=1<<L;size=N**d;rec=list(zip(*np.where(relation(L,0,0))));digits=np.array([word_digits(i,N,d) for i in range(size)]);xs=[];ys=[]
    for z in product(rec,repeat=d):xs.append(sum(int(x)*N**i for i,(x,y) in enumerate(z)));ys.append(sum(int(y)*N**i for i,(x,y) in enumerate(z)))
    candidates=[];cost=[];x=np.array(xs);y=np.array(ys)
    for parts in product(rect,repeat=d):
        aa=[np.isin(digits[:,i],p[0]) for i,p in enumerate(parts)];bb=[np.isin(digits[:,i],p[1]) for i,p in enumerate(parts)];A=np.logical_and.reduce(aa);B=np.logical_and.reduce(bb);hits=A[x]&B[y]
        if not np.any(hits):continue
        a,b=np.flatnonzero(A),np.flatnonzero(B);mask=int.from_bytes(np.packbits(hits,bitorder='little').tobytes(),'little');candidates.append((a,b,mask));cost.append(Q(len(a)+len(b),size)/al**d+Q(len(a)*len(b),size*size)/beta**d)
    chosen=greedy(candidates,(1<<len(x))-1,cost);assert chosen is not None
    from proofs import logq
    return [(d*logq(al/beta)[0]/4,member_tables(chosen,size))]


def prepare(n,G,k1,spans,forced=None,formal=False,batch=None):
    a,b=shifts(n);groups=defaultdict(list);taken=0;E=offers() if spans else {};batch=batch or max(1,(n.bit_length()-1)//12)
    for h,L,*req in spans:
        mark=((1<<L)-1)<<h if h>=0 else 0
        if h<0 or L<2 or h+L>n-a or mark&taken:raise ValueError('invalid window')
        taken|=mark;m=(1<<L)-1;s,t,_,_,_=canonical(L,(G>>h)&m,(G>>(a+h))&m);k=L,s,t
        kind=req[0] if req else E[k][2]
        if kind=='literal' and (L,s,t)!=(9,0,0):raise ValueError('invalid literal')
        groups[kind,L,s,t].append((h,L))
    sets=[];balance=Q(0)
    for (kind,L,s,t),allspans in groups.items():
        for i in range(0,len(allspans),batch):
            group=allspans[i:i+batch];d=len(group);m=(1<<L)-1;raw=[((G>>h)&m,(G>>(a+h))&m) for h,_ in group];norms=[canonical(L,x,y)[2:] for x,y in raw]
            if kind=='legacy':
                import catalogue
                gain,neg_charge,u,v,spec,diff=legacy()[L,s,t]
                _,_,mx,my,active=canonical(L,u,v)
                for span,norm0 in zip(group,norms):
                    reverse=balance*diff>0
                    _,raw_tables=catalogue.factor(u|(v<<L),L,(0,L,*spec),reverse)
                    size=1<<L
                    canon=[[raw_tables[0][x^mx] for x in range(size)],
                           [raw_tables[1][shear(x,L,active)^my] for x in range(size)]]
                    tables=[canonical_keys(canon[j],(L,),(norm0,),j) for j in (0,1)]
                    sets.append([(Q(-neg_charge,PRICE),([span],tables))])
                    balance+=-diff if reverse else diff
                continue
            if kind=='gray':
                slack=1
                while slack**3<d*d:slack+=1
                r=Q(PARAMS[L][0],20)*d-5*slack;table=cap_factor([(L,x,y) for x,y in raw],int(r));sets.append([(d*gray_cost(L)[1],(group,table))]);continue
            if kind=='prior':opts=[(max(Q(0),Q(2,5)*k*STEP*SCORE_TICK),v) for k,v in prior_dictionaries((L,)*d)]
            elif kind=='literal':opts=literal_group(L,d)
            else:
                val=E.get((L,s,t),(0,))[0]
                # An explicitly selected lower-priced model uses its own guarantee.
                if E.get((L,s,t),(0,0,None))[2]!=kind:
                    import csv
                    filename=HERE/(f'prices{L}.csv' if kind=='score' else f'{kind}-prices{L}.csv')
                    val=next(int(r['gain_microbits_floor']) for r in csv.DictReader(filename.open()) if int(r['s'])==s and int(r['t'])==t)
                opts=score_group(kind,L,s,t,d,val,formal)
            sets.append([(shift,(group,[canonical_keys(table[side],(L,)*d,norms,side) for side in (0,1)])) for shift,table in opts])
    plans=[]
    for selected in product(*sets):
        g=int(Q(a,4)+sum(x[0] for x in selected)) if forced is None else forced
        if not 0<=g<n:raise ValueError('cut outside word')
        seen,axes=grid(n,g,k1)
        prefix=(1<<taken.bit_length())-1
        if seen&prefix!=prefix:raise ValueError('hidden prefix below ordinary score digit')
        plans.append((g,(seen,axes,[x[1] for x in selected])))
    return plans


def solve(case,python=False):
    n=case['n'];N=1<<n;k1,k2,G=[case[k]%N for k in ('K1','K2','G')];rows=case['rows']
    if n<8 or not (k1&k2&1) or len(rows)!=n or any(not(0<=x<N and 0<=y<N and z in (0,1)) for x,y,z in rows):raise ValueError('invalid instance')
    if len(w19.Elim([x|(y<<n) for x,y,_ in rows]).pivots)!=n:raise ValueError('matrix lacks full rank')
    from folded_grid import best_dilation,parameters,plan
    a,_=shifts(n)
    if 'dilation' in case:
        plans=plan(n,k1,case['dilation'],case.get('cut'))
    elif 'high_window' in case:
        from high_window import factor
        q=case['high_window'];plans=factor(n,k1,G,case['cut'],q['h'],q['c'],q['j'])
    else:
        spans=case['blocks'] if 'blocks' in case else choose(n,G)
        automatic='blocks' not in case and 'cut' not in case
        gain=Q(0)
        if automatic:
            for h,L in spans:
                mask=(1<<L)-1;key=(L,*canonical(L,G>>h&mask,G>>(a+h)&mask)[:2])
                gain+=Q(offers()[key][0],PRICE)
        q=best_dilation(n,k1) if automatic else 1
        if automatic and parameters(n,k1,q)[2]<n-Q(a,4)-gain:
            plans=plan(n,k1,q)
        else:
            plans=prepare(n,G,k1,spans,case.get('cut'),case.get('formal',False))
    groups=defaultdict(list);found=set()
    for g,part in plans:groups[g].append((g,part))
    for g,parts in groups.items():
        if not python and n<=64 and g<=20 and all(sum(L for _,L in ss)<=25 for _,(_,_,factors) in parts for ss,_ in factors):found.update(native(n,g,n,0,'file',G,k1,k2,parts,rows))
        else:
            for _,part in parts:found.update(w19.prefix(n,k1,k2,G,rows,g,part))
    return sorted(found)

if __name__=='__main__':
    cli=ArgumentParser();cli.add_argument('instance');cli.add_argument('--python',action='store_true');args=cli.parse_args();print(json.dumps(solve(json.loads(Path(args.instance).read_text()),args.python)))
