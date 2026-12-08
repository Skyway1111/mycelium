"""Apply a certified recurring window to a supplied full-rank instance."""
import argparse
from fractions import Fraction as Q
from math import comb,lcm
from pathlib import Path
import json
import sys
from local import *
from period_query import find,search


def cut(n,a,b,end,A,B):
    return max(0,min(n-2*b-end,round((a+A-B)/4)))


def marker_passes(n,a,b,end,spans,L,D):
    d=len(spans)//2;N=1<<L;p=Q(2,N);q=Q(D,N);best=None
    # The rational binomial and greedy cover bounds allow a separate cut for each tail.
    f=Q(0)
    for k in range(1,d+1):
        f+=comb(d,k-1)*p**(k-1)*(1-p)**(d-k+1)
        Btail=logq(f)[1];gt=cut(n,a,b,end,0,Btail)
        for s in range(1,k+1):
            count=min(Q(comb(d,s)),(d+2)*Q(comb(d,s),comb(k,s)))
            A=max(Q(0),logq(count*(2*q)**s)[1]);B=2*s*logq(q)[1];g=cut(n,a,b,end,A,B)
            score=max(n-g+A,n-a+3*g+B,n-gt,n-a+3*gt+Btail)
            if best is None or score<best[0]:best=(score,g,gt,k,s)
    if best is None:return [(a//4,[])]
    _,g,gt,k,s=best
    return [(gg,[dict(kind='markers',blocks=spans[:2*d],twins=True,threshold=k,picks=s,mode=mode)]) for gg,mode in [(g,'typical'),(gt,'left-tail'),(gt,'right-tail')]]


def passes(n,G,start,L,step,end=None):
    a,b=shifts(n);end=n//32 if end is None else end;N=1<<L
    if not 6<=L<=16 or start<0 or step<L or end>n-a:raise ValueError('invalid repeat window')
    s=(G>>start)%N;t=(G>>(a+start))%N;found=find(L,s,t)
    if not found:raise ValueError('no catalog certificate for this window')
    spans=[[j,L] for j in range(start,end-L+1,step) if (G>>j)%N==s and (G>>(a+j))%N==t]
    if not spans:return [(a//4,[])]
    kind,param=found;d=len(spans)
    if kind=='marker':return marker_passes(n,a,b,end,spans,L,param[0])
    if kind=='midpoint':
        _,A,B=certified(L);g=cut(n,a,b,end,d*A,d*B);sl=0
        while sl**3<d*d:sl+=1
        thr=(Q(PARAMS[L][0],20)*d-5*sl).__floor__()
        return [(g,[dict(kind=kind,blocks=spans,threshold=thr)])]
    if kind=='signed':
        r=2+signed.center(s,L)[0]+signed.center(t,L)[0];_,rad=signed.radius(L,r);delta=Q(r,L)
        u=1-signed.entropy(rad)[1];h=(1-delta)*(1-signed.entropy((rad-delta/2)/(1-delta))[0]);U=d*L
        return [(cut(n,a,b,end,U*(h-u),U*(h-2*u)),[dict(kind=kind,blocks=spans,radius=(rad*U).__ceil__())])]
    if kind=='seam':k,c,e=param;moment=seam_mom(L,k,e)
    else:k,e=param;c=0;moment=proj_mom(L,k,e)
    A=(logq(moment[0])[1]+logq(moment[1])[1])*d/2;B=d*logq(moment[2])[1]
    return [(cut(n,a,b,end,A,B),[dict(kind=kind,k=k,good=c,blocks=[span],reverse=bool(i%2)) for i,span in enumerate(spans)])]


def run(spec,plan,python=False):
    n=spec['n'];N=1<<n;k1,k2,G=(spec[x]%N for x in ('K1','K2','G'));rows=spec['rows'];a,_=shifts(n)
    if n<8 or not k1&k2&1 or len(rows)!=n or any(not(0<=l<N and 0<=r<N and bit in (0,1)) for l,r,bit in rows) or len(Elim([l|r<<n for l,r,_ in rows]).pivots)!=n:raise ValueError('invalid instance')
    found=set()
    for g,fs in plan:
        seen,axes=grid(n,g,k1)
        if any((seen+1)&((1<<(h+w))-1) for f in fs for h,w in f['blocks']):raise ValueError('window outside visible prefix')
        prep=(seen,axes,[normalized_factor(G,a,f) for f in fs]);small=all(sum(w for h,w in spans)<=25 for spans,t in prep[2])
        if not python and n<=64 and g<=20 and small and (HERE/'physical').exists():found.update(native(n,g,n,0,'file',G,k1,k2,[prep],rows))
        else:found.update(w19.prefix(n,k1,k2,G,rows,g,prep))
    return sorted(found)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('instance',type=Path);p.add_argument('--window',nargs=3,type=int,metavar=('START','WIDTH','STEP'));p.add_argument('--lanes',nargs=2);p.add_argument('--python',action='store_true');args=p.parse_args();spec=json.loads(args.instance.read_text())
    if args.lanes:
        item=search(*args.lanes)
        if not item:raise SystemExit('no qualifying window through 16 bits')
        start,L,*_=item;per=lcm(*(len(s) for s in args.lanes));step=per*((L+per-1)//per)
    elif args.window:start,L,step=args.window
    else:p.error('specify --window or --lanes')
    print(json.dumps(run(spec,passes(spec['n'],spec['G'],start,L,step),args.python)))
