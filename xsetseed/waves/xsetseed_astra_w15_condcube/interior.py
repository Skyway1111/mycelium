"""Exact two-dimensional range reporting for interior output rows and short residues."""
import argparse
import bisect
from pathlib import Path
from random import Random
import sys

import numpy as np

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'xsetseed_astra_w13_fullcube'))
from cubes import physical,parameters,K1
from strip import mix,solutions,image,linear_array,read_columns


def windows(q,s,p,digit):
    N=1<<(s+p)
    q=q%N
    if 1<<s < q:
        inv=pow(q,-1,N)
        spans=[(z,z+1) for z in sorted(inv*x%N for x in range(digit<<s,(digit+1)<<s))]
    else:
        spans=[]
        for j in range(q):
            lo=(j*N+(digit<<s)+q-1)//q
            hi=(j*N+((digit+1)<<s)+q-1)//q
            if lo<hi: spans.append((lo,hi))
    blocks=[]
    for lo,hi in spans:
        while lo<hi:
            size=1<<((hi-lo).bit_length()-1)
            if lo: size=min(size,lo&-lo)
            blocks.append((lo,size)); lo+=size
    return blocks


def segments(blocks,akey,lowadd,N):
    out=[]
    for start,size in blocks:
        lo=((start^(akey&-size))-lowadd)%N
        if lo+size<=N: out.append((lo,lo+size))
        else: out.extend(((lo,N),(0,lo+size-N)))
    return out


class RangeIndex:
    """Canonical left intervals, with a sorted right array at each node."""
    def __init__(self,records):
        vals=sorted(records)
        self.left=[x for x,y,u in vals]
        self.size=1<<(max(1,len(vals))-1).bit_length()
        self.rows=[[] for _ in range(2*self.size)]
        for j,(x,y,u) in enumerate(vals):
            k=self.size+j
            while k:
                self.rows[k].append((y,u));k//=2
        for row in self.rows: row.sort()

    def lookup(self,left,right):
        for lo,hi in left:
            i=bisect.bisect_left(self.left,lo)+self.size
            j=bisect.bisect_left(self.left,hi)+self.size
            while i<j:
                nodes=[]
                if i&1: nodes.append(i);i+=1
                if j&1: j-=1;nodes.append(j)
                for k in nodes:
                    row=self.rows[k]
                    for a,b in right:
                        for pos in range(bisect.bisect_left(row,(a,)),bisect.bisect_left(row,(b,))):
                            yield row[pos][1]
                i//=2;j//=2


def sides(n,a,b,g,k1,c,raw_base,raw_free):
    # Position ownership by residue. Fixed native slice bits use the same band arithmetic.
    owner=[int(i%a>=c) for i in range(n)]
    cuts=[0]+[i for i in range(1,n) if owner[i]!=owner[i-1]]+[n]
    result=[]
    for side in (0,1):
        runs=[(j,lo,hi) for j,(lo,hi) in enumerate(zip(cuts,cuts[1:])) if owner[lo]==side]
        mask=sum((1<<hi)-(1<<lo) for j,lo,hi in runs)
        bits=[i for i in range(n) if raw_free&mask&(1<<i)]
        base=raw_base&mask
        records={}
        ins=[j for j,lo,hi in runs if lo]
        for seq in range(1<<len(ins)):
            given=sum(((seq>>k)&1)<<(j-1) for k,j in enumerate(ins))
            for raw_i in range(1<<len(bits)):
                raw=base
                for k,i in enumerate(bits): raw|=((raw_i>>k)&1)<<i
                key=given; high=0
                for j,lo,hi in runs:
                    radix=1<<(hi-lo)
                    carry=(given>>(j-1))&1 if j else 0
                    digit=((raw>>lo)%(radix))+((g>>lo)%radix)+carry
                    high|=(digit%radix)<<lo
                    if hi<n: key|=(digit//radix)<<j
                y=[k1*(z^(z>>a)) % (1<<n) for z in (raw,high)]
                records.setdefault(key,[]).append((*y,raw))
        result.append(records)
    return result


def report(n,k1,k2,g,base,free,ml,mh,target,s,p,stats):
    a,b=(30*n+32)//64,(27*n+32)//64
    width=s+p
    N=1<<n; mod=1<<width
    obs=(ml,mh)
    exterior={}
    for half in obs:
        for i,z in enumerate(half):
            if s<=i<s+p: continue
            while z:
                j=z.bit_length()-1
                if j not in exterior: exterior[j]=z;break
                z^=exterior[j]
    def quotient(z):
        for j in sorted(exterior,reverse=True):
            if z>>j&1: z^=exterior[j]
        return z
    cols=[quotient(half[i]) for half in obs for i in range(s,s+p)]
    permitted=[]
    for digits in solutions(cols,quotient(target)):
        permitted.append([windows(k2,s,p,(digits>>(j*p)) % (1<<p)) for j in (0,1)])
    if not permitted: return
    aa,bb=sides(n,a,b,g,k1,width,base,free)
    for key in aa.keys()&bb.keys():
        index=RangeIndex([((x>>b)%mod,(y>>b)%mod,u) for x,y,u in bb[key]])
        for blocks in permitted:
            for x,y,u in aa[key]:
                sr=[]
                for part,z in enumerate((x,y)):
                    sr.append([segments(blocks[part],z%mod,(z>>b)+carry,mod) for carry in (0,1)])
                for i in (0,1):
                    for j in (0,1):
                        for ub in index.lookup(sr[0][i],sr[1][j]):
                            stats[0]+=1
                            seed=u|ub
                            # Verify the guessed carries into bit b; then each valid point is unique.
                            ok=True
                            for v,stage,guess in [(seed,x,i),((seed+g)%N,y,j)]:
                                actual=(k1*(v^(v>>a))-stage)%N
                                cin=((actual% (1<<b))+(stage% (1<<b)))>>b
                                if cin!=guess: ok=False;break
                            if not ok: continue
                            left,right=mix(seed,n,k1,k2),mix(seed+g,n,k1,k2)
                            if image(left,ml)^image(right,mh)==target:
                                yield seed


def audit(n):
    rnd=Random(n+15802)
    a,b=(30*n+32)//64,(27*n+32)//64
    if n<64:
        base,free=0,(1<<n)-1
        g=rnd.getrandbits(n)
        s=max(1,round(n*12/64));p=max(1,round(n*5/64))
        # Small G and dense G alternate. The full domains include boundary carries.
        if n>=20 and n%2==0: g=(1<<((3*n)//4))|3
    else:
        base,free,_=physical(n,'prod',20)
        _,_,g=parameters(n,'prod')
        s,p=6,4
    h=max(2,min(5,round(n*8/64)))
    lowq=rnd.getrandbits(h)|(1<<(h-1))|1
    k2=lowq+(rnd.getrandbits(n-s-p)<<(s+p))
    k1=(rnd.getrandbits(n)|1) if n!=64 else K1
    # Rank n follows from independent left exterior coordinates and the interior singleton rows.
    ext=[j for j in range(n) if not s<=j<s+p]
    lefttop=ext[:n-2*p]
    ml=[0]*n; mh=[0]*n
    for j in range(p): ml[s+j]=1<<j; mh[s+j]=1<<(p+j)
    for i,j in enumerate(lefttop,2*p): ml[j]|=1<<i
    for j in range(n): mh[j]|=rnd.getrandbits(n-2*p)<<(2*p)
    witness=base|(rnd.getrandbits(n)&free)
    targets=[image(mix(witness,n,k1,k2),ml)^image(mix(witness+g,n,k1,k2),mh)]
    if n<=18 or n==64: targets.append(rnd.getrandbits(n))
    bits=[i for i in range(n) if free>>i&1]
    oracle={t:[] for t in targets}
    for lo in range(0,1<<len(bits),1<<18):
        z=np.arange(lo,min(1<<len(bits),lo+(1<<18)),dtype=np.uint64)
        if n<64: u=z
        else:
            u=np.full_like(z,base)
            for k,i in enumerate(bits): u|=((z>>k)&1)<<i
        x,y=mix(u,n,k1,k2),mix(u+g,n,k1,k2)
        primary=((x>>s)&((1<<p)-1)) | (((y>>s)&((1<<p)-1))<<p)
        for t in targets:
            live=primary==t% (1<<(2*p))
            obs=linear_array(x[live],ml)^linear_array(y[live],mh)
            oracle[t]+=u[live][obs==t].tolist()
    for t in targets:
        counts=[0]
        hits=sorted(report(n,k1,k2,g,base,free,ml,mh,t,s,p,counts))
        assert hits==oracle[t],(n,t,len(hits),len(oracle[t]))
        yield [n,s,p,lowq,t,1<<len(bits),*counts,len(hits)]


def mixed_check(n):
    rnd=Random(18001+n)
    a,b=(30*n+32)//64,(27*n+32)//64
    s,p=max(1,n//9),max(1,n//20)
    if n==64:
        base,available,_=physical(n,'prod',20)
        bits=[i for i in range(n) if available>>i&1][::2]
        free=sum(1<<i for i in bits)
        _,_,g=parameters(n,'prod')
    else:
        base=0;free=(1<<n)-1;bits=list(range(n));g=rnd.getrandbits(n)
    k1=rnd.getrandbits(n)|1
    q=3
    k2=q|(rnd.getrandbits(n-s-p)<<(s+p))
    ml=[1<<i for i in range(n)]
    for _ in range(6*n):
        i,j=rnd.sample(range(n),2);ml[i]^=ml[j]
    mh=ml.copy()
    exterior=[j for j in range(n) if not s<=j<s+p]
    for _ in range(5*n):
        i,j=rnd.sample(exterior,2);mh[i]^=mh[j]
    raw=np.full(1<<len(bits),base,dtype=np.uint64)
    ids=np.arange(len(raw),dtype=np.uint64)
    for j,i in enumerate(bits): raw|=((ids>>j)&1)<<i
    labels=linear_array(mix(raw,n,k1,k2),ml)^linear_array(mix(raw+g,n,k1,k2),mh)
    for target in sorted({int(labels[11]),rnd.getrandbits(n)}):
        counts=[0]
        hits=sorted(report(n,k1,k2,g,base,free,ml,mh,target,s,p,counts))
        assert hits==raw[labels==target].tolist()
        yield [n,s,p,q,target,len(raw),*counts,len(hits)]


def solve_cli(args):
    ap=argparse.ArgumentParser(description='Stream every seed passing the supplied matrix')
    for key in ('n','K1','K2','G','target','s','p'):
        ap.add_argument(key,type=lambda z:int(z,0))
    ap.add_argument('--base',type=lambda z:int(z,0),default=0)
    ap.add_argument('--free',type=lambda z:int(z,0))
    a=ap.parse_args(args)
    n=a.n;N=1<<n
    if n<12 or not (0<a.K1<N and a.K1&1 and 0<a.K2<N and a.K2&1 and 0<=a.G<N):
        ap.error('require n>=12, odd n-bit multipliers and n-bit stride')
    if a.s<0 or a.p<1 or a.s+a.p>min((30*n+32)//64,n-(27*n+32)//64):
        ap.error('out-of-range interior window')
    free=N-1 if a.free is None else a.free
    if not (0<=free<N and 0<=a.base<N and not free&a.base):
        ap.error('base and free mask must be disjoint n-bit words')
    cols,r=read_columns(sys.stdin,n)
    if not 0<=a.target<1<<r:
        ap.error('target does not fit the supplied rows')
    for u in report(n,a.K1,a.K2,a.G,a.base,free,*cols,a.target,a.s,a.p,[0]):
        print(u)


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='solve':
        solve_cli(sys.argv[2:]);sys.exit()
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('n',nargs='*',type=int)
    ap.add_argument('--mixed',action='store_true')
    args=ap.parse_args()
    print('n,start,width,short_residue,target,raw_domain,candidates,hits',flush=True)
    for n in args.n or ([*range(12,17),64] if args.mixed else [*range(12,25),64]):
        for row in (mixed_check(n) if args.mixed else audit(n)): print(*row,sep=',',flush=True)
