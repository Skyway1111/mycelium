"""All ordered 6..16-bit stride pairs, counted by bit-parallel row recurrences."""
import argparse
from collections import defaultdict
from functools import cache
from math import gcd
from zipfile import ZipFile
from physical import HERE,W19
from markers import degree

EXPAND=[sum(3<<(2*k) for k in range(8) if b>>k&1).to_bytes(2,'little') for b in range(256)]

def twice(row,nbits):
    return int.from_bytes(b''.join(EXPAND[b] for b in row.to_bytes((nbits+7)//8,'little')),'little')

def rotate(word,shift,N,mask):
    shift%=N
    return ((word<<shift)&mask)|(word>>(N-shift))

@cache
def naf(x):
    if not x:return 0
    if not x&1:return naf(x//2)
    if x==1:return 1
    return 1+naf((x+(1 if x%4==3 else -1))//2)

def budget(g,L):
    mod=1<<(L-1);z=(g+(g&1))%mod
    return min(naf(z),naf(mod-z))

def necklaces(p,L):
    seen=bytearray(1<<p);mask=(1<<L)-1
    repeat=((1<<(p*((L+p-1)//p)))-1)//((1<<p)-1)
    for word in range(1<<p):
        if seen[word]:continue
        z=word;windows=[]
        while not seen[z]:
            seen[z]=1;windows.append((z*repeat)&mask)
            z=(z>>1)|((z&1)<<(p-1))
        if len(windows)==p:yield windows


def phase_hits(rows,first,second):
    period=gcd(len(first),len(second));full=(1<<period)-1;hit=0
    for i,x in enumerate(first):
        row=rows[x]
        for j,y in enumerate(second):
            if row[y>>3]>>(y&7)&1:hit|=1<<((j-i)%period)
        if hit==full:break
    return hit.bit_count()


def periodic(rows,L,maxperiod):
    for p in range(1,maxperiod+1):
        ok=allphase=primitive=0
        for word in necklaces(p,L):
            count=phase_hits(rows,word,word)
            weight=sum(x&1 for x in word)
            if L>=7 and 12*min(weight,p-weight)<p:assert count==p
            primitive+=p;ok+=p*count;allphase+=p*(count==p)
        yield p,primitive,p*primitive,ok,allphase


def mixed_periods(rows,L,maximum):
    groups={p:list(necklaces(p,L)) for p in range(1,maximum+1)}
    for p in groups:
        for q in groups:
            one=p*q//gcd(p,q)
            ok=one*sum(phase_hits(rows,left,right) for left in groups[p] for right in groups[q])
            yield p,q,p*q*len(groups[p])*len(groups[q]),ok

def main():
    p=argparse.ArgumentParser();p.add_argument('--through',type=int,default=16);p.add_argument('--periods',type=int,default=20);p.add_argument('--mixed-periods',type=int,default=8);args=p.parse_args()
    stars=defaultdict(dict)
    with (HERE/'projected.txt').open() as f:
        for line in f:
            l,s,t,k,e=map(int,line.split());stars[l,s][t]=stars[l,s].get(t,0)|(1<<k)
    seam=defaultdict(set)
    with (HERE/'seams.txt').open() as f:
        for line in f:
            l,s,t,*_=map(int,line.split());seam[l,s].add(t)
    rows=[0,0]; archive=ZipFile(W19/'patterns.zip')
    print('L,ordered,arbitrary_min_through_12_or_endpoint,projected_star,seam_cover,signed_midpoint,union_including_substrings',flush=True)
    for L in range(2,args.through+1):
        N=1<<L;half=N//2;mask=(1<<N)-1
        D=[degree(L,z) for z in range(N)]
        ep=sum(1<<d for d in range(N) if D[d]**5<N*N)
        rev=sum(1<<(-1-d)%N for d in range(N) if ep>>d&1)
        nafs=[budget(z,L) for z in range(N)]
        mids={t:sum(1<<d for d in range(N) if L>5*(2+t+nafs[d])) for t in set(nafs)}
        both=archive.read(f'union-{L}.bits') if L<=12 else b''
        mk=archive.read(f'marker-{L}.bits') if L<=12 else b''
        rowbytes=N//8
        wide=[twice(old,half) for old in rows];out=[];nstar=nmid=nep=nseam=0
        for s in range(N):
            a=rotate(ep,s,N,mask)|rotate(rev,-s,N,mask)
            if L<=12:
                if L<3:old=(int.from_bytes(both,'little')>>(s*N))% (1<<N);marker=(int.from_bytes(mk,'little')>>(s*N))%(1<<N)
                else:old=int.from_bytes(both[s*rowbytes:(s+1)*rowbytes],'little');marker=int.from_bytes(mk[s*rowbytes:(s+1)*rowbytes],'little')
                assert not a&~marker;a=marker
            else:old=0
            proj=stars.get((L,s),{});pbits=sum(1<<t for t in proj);nstar+=len(proj);nep+=a.bit_count()
            mid=mids[nafs[s]];nmid+=mid.bit_count()
            se=seam.get((L,s),());nseam+=len(se);sb=sum(1<<y for y in se)
            prev=rows[s%half];out.append(old|a|mid|pbits|sb|wide[s//2]|prev|(prev<<half))
        rows=out
        if L>=6:print(L,N*N,nep,nstar,nseam,nmid,sum(r.bit_count() for r in rows),sep=',',flush=True)
    if args.periods or args.mixed_periods:
        for i,row in enumerate(rows):rows[i]=row.to_bytes((N+7)//8,'little')
    if args.periods:
        with (HERE/'periods.csv').open('w') as f:
            print('period,primitive_words,word_phases,covered_word_phases,all_phase_words',file=f)
            for row in periodic(rows,args.through,args.periods):print(*row,sep=',',file=f)
    if args.mixed_periods:
        with (HERE/'mixed-periods.csv').open('w') as f:
            print('left_period,right_period,primitive_ordered_word_pairs,covered_pairs',file=f)
            for row in mixed_periods(rows,args.through,args.mixed_periods):print(*row,sep=',',file=f)
if __name__=='__main__':main()
