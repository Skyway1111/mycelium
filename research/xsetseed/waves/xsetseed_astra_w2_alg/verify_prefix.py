"""Small-width end-to-end prefix join, plus verification of the 64-bit type table."""
import collections, functools, json, math, subprocess
from common import *
from mq import nonzero, total, linear_basis

def inverse(x,s,n):
    while s<n:x^=x>>s;s*=2
    return x

def parameters(n,f):
    m,a,b=params(n)
    h=1<<f;l=n-f;lowmask=(1<<l)-1
    diff=[inverse(i<<l,a,n) for i in range(h)];aff=functools.reduce(int.__or__,diff,0)
    bands=[i for i in range(l) if aff>>i&1];gaps=[];i=0
    while i<l:
        if aff>>i&1:i+=1;continue
        j=i
        while i<l and not (aff>>i&1):i+=1
        gaps.append((j,i-j))
    def key(base):
        k=[base&aff]
        for lo,length in gaps:
            mask=(1<<length)-1;x=((base>>lo)+(G>>lo))&mask
            k.append((x^((x+1)&mask),int(x<(G>>lo&mask)),int(x==mask)))
        return tuple(k)
    def groups(base):
        mapping=collections.defaultdict(list)
        for z,d in enumerate(diff):
            u=((base^d)+G)&m;mapping[(u^(u>>a))&lowmask].append(z)
        return list(mapping.values())
    return diff,key,groups

def solve(I,f,base_start=0,base_stop=None,certify=True):
    n=I['n'];m,a,b=params(n);l=n-f;k=l-b;msk=(1<<k)-1
    assert k>0
    diff,key,groups=parameters(n,f);qr=n-k
    # Row-transform on high columns once. Coefficient over syndrome rows kept as witness.
    piv={};cons=[]
    for i,row in enumerate(I['rows']):
        r=((row&m)>>k)|((row>>(n+k))<<qr);w=1<<i
        while r:
            j=r.bit_length()-1
            if j not in piv:piv[j]=(r,w);break
            e,s=piv[j];r^=e;w^=s
        if not r:cons.append(w)
    free=[j for j in range(2*qr) if j not in piv];eta=len(free)
    def high(rhs,assignment):
        v=sum(((assignment>>i)&1)<<j for i,j in enumerate(free))
        for j,(r,w) in sorted(piv.items()):v|=(((r&v).bit_count()^(w&rhs).bit_count())&1)<<j
        return v
    def F(u):
        y=((u^(u>>a))*K1)&m
        return ((y^(y>>b))*K2)&m
    def low_output(v):
        y=(v*K1)&((1<<l)-1)
        return ((y^(y>>b))*K2)&msk
    def inv(x):
        for K,s in [(K2,b),(K1,a)]:x=inverse(x*pow(K,-1,1<<n)&m,s,n)
        return x
    def syndrome(z):return sum(((z&r).bit_count()&1)<<i for i,r in enumerate(I['rows']))
    cache={};hist=collections.Counter();ans=[];checks=0
    if base_stop is None:base_stop=1<<l
    if not 0<=base_start<=base_stop<=1<<l:raise ValueError('base range')
    for base in range(base_start,base_stop):
        left_low=low_output(base^(base>>a))
        typ=key(base)
        if typ not in cache:cache[typ]=groups(base)
        for family in cache[typ]:
            hist[len(family)]+=1
            sample=base^diff[family[0]]
            upper_seed=(sample+G)&m
            low=left_low|(low_output(upper_seed^(upper_seed>>a))<<n);rhs=syndrome(low)^I['t']
            if any((rhs&s).bit_count()%2 for s in cons):continue
            if len(family)<=1<<eta:
                checks+=len(family)
                for z in family:
                    u=base^diff[z]
                    if syndrome(F(u)|(F((u+G)&m)<<n))==I['t']:ans.append(u)
            else:
                checks+=1<<eta
                for z in range(1<<eta):
                    v=high(rhs,z)
                    x=(low&m)|((v&((1<<qr)-1))<<k)
                    h=(low>>n)|((v>>qr)<<k)
                    u=inv(x);sel=u>>(n-f)
                    if (u^diff[sel])==base and sel in family and F((u+G)&m)==h:ans.append(u)
    if 'oracle' in I:
        assert sorted(ans)==sorted(u for u in I['oracle'] if base_start<=(u^diff[u>>l])<base_stop)
    if certify and base_start==0 and base_stop==1<<l:
        cert=json.loads(subprocess.check_output(['./classes',str(n),str(f)]))
        assert hist=={i:c for i,c in enumerate(cert['histogram']) if c}
    return dict(n=n,trial=I.get('trial'),f=f,k=k,eta=eta,sols=sorted(ans),reference=I.get('oracle'),checks=checks,classes=sum(hist.values()),types=len(cache),histogram=[hist[i] for i in range(1+(1<<f))],base_start=base_start,base_stop=base_stop)

if __name__=='__main__':
    import sys
    if len(sys.argv)>1:
        import argparse
        ap=argparse.ArgumentParser()
        ap.add_argument('instance');ap.add_argument('--free',type=int,default=5);ap.add_argument('--start',type=int,default=0);ap.add_argument('--stop',type=int)
        args=ap.parse_args()
        print(json.dumps(solve(json.loads(Path(args.instance).read_text()),args.free,args.start,args.stop,False)))
        sys.exit()
    for n in range(8,21,2):
        f=max(1,n//2-params(n)[2])
        for trial in range(2):
            record=solve(lookup(n,trial,2),f)
            print(json.dumps(record),flush=True)
