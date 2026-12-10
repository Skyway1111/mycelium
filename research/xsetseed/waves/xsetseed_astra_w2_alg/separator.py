"""Validate the striped-boundary proof, without using transcript discovery as a speed benchmark."""
import collections,json,random
from common import *
def color(n,i):return (128*i//n)%2
def boundary(n,C):
    mask,a,b=params(n)
    return [i for i in range(1,n) if C[i]!=C[i-1]],[[i for i in range(n-s) if C[i]!=C[i+s]] for s in (a,b)]
def trace(u,n,C):
    m,a,b=params(n);cut,edges=boundary(n,C)
    def addition(u):
        z=0;c=0;states=[]
        for i in range(n):
            if i in cut:states.append(c)
            s=(u>>i&1)+(G>>i&1)+c;z|=(s&1)<<i;c=s>>1
        return z,states
    def multiply(u,K):
        z=0;c=0;states=[]
        for i in range(n):
            if i in cut:states.append(c)
            s=(u>>i&1)*K+c;z|=(s&1)<<i;c=s>>1
        assert z==u*K&m
        return z,states
    h,cs=addition(u)
    gu,gh=[multiply(v^(v>>a),K1&m) for v in (u,h)]
    y,cy=gu;yh,cyh=gh
    x,cx=multiply(y^(y>>b),K2&m);xh,cxh=multiply(yh^(yh>>b),K2&m)
    edgevals=lambda v,e,s:tuple(v>>(i+s)&1 for i in e)
    return tuple(cs+cy+cyh+cx+cxh)+sum((edgevals(v,e,s) for v,e,s in [(u,edges[0],a),(h,edges[0],a),(y,edges[1],b),(yh,edges[1],b)]),()),x|(xh<<n)

def structural():
    checked=[]
    for n in [*range(8,400),511,512,513,1024,2048,4097,10000]:
        C=[color(n,i) for i in range(n)];cuts,edges=boundary(n,C)
        assert len(cuts)<=127 and max(map(len,edges))<=128 and abs(sum(C)-n/2)<=64
        checked.append((n,abs(sum(C)-n/2),len(cuts),*map(len,edges)))
    return max(x[1] for x in checked),max(x[2] for x in checked),max(max(x[3:]) for x in checked),len(checked)

def joincheck(n,C):
    I=generate(n);pa=sum(1<<i for i in range(n) if not C[i]);xa=pa|(pa<<n)
    tables=collections.defaultdict(lambda:({},{},0));mask=(1<<n)-1
    for u in range(1<<n):
        key,x=trace(u,n,C);A,B,k=tables[key]
        assert A.setdefault(u&pa,x&xa)==x&xa and B.setdefault(u&~pa,x&~xa)==x&~xa
        tables[key]=(A,B,k+1)
    ans=[];pairs=0
    sy=lambda x:sum(((x&r).bit_count()&1)<<j for j,r in enumerate(I['rows']))
    for A,B,k in tables.values():
        assert len(A)*len(B)==k
        pairs+=k
        buckets=collections.defaultdict(list)
        for u,x in A.items():buckets[sy(x)].append(u)
        for h,y in B.items():ans.extend(u|h for u in buckets[sy(y)^I['t']])
    assert pairs==1<<n and sorted(ans)==enumerate_ref(I)
    return dict(n=n,mask=pa,transcripts=len(tables),max_fiber=max(t[2] for t in tables.values()),solutions=sorted(ans),pairs=pairs)

def adversarial():
    rng=random.Random(9419);out=[]
    for n in [256,512,1024]:
        m,a,b=params(n);ones=(1<<n)-1;v=(1<<(n//2))-1
        def F(x):
            y=(x^(x>>a))*K1&m
            return (y^(y>>b))*K2&m
        def R(x):return x^(ones if (x&v).bit_count()%2 else 0)
        def B(x):return x^(ones if x.bit_count()%2 else 0)
        good=0;boundgood=0
        for _ in range(2000):
            u=rng.getrandbits(n);h=(u+G)&m
            x,xh=F(u),F(h)
            if (x^xh)>>204==0:good+=1
            def safe(x,k,d):return d<=(x&((1<<k)-1))<(1<<k)-d
            y=(u^(u>>a))*K1&m
            if (u&((1<<68)-1))+G>=1<<68 or not safe(y,136,1<<132) or not safe(x,204,1<<200):continue
            boundgood+=1
            assert (x^xh)>>204==0
            t=R(x)^R(B(xh))
            assert t==R((x^xh)^(ones if xh.bit_count()%2 else 0))
        out.append(dict(n=n,trials=2000,sufficient_event=boundgood,low_difference=good))
    return out
if __name__=='__main__':
    # Small arbitrary partitions exercise cross-shift and carry edges even where the asymptotic striping degenerates.
    checks=[]
    for n in [8,10,12]:
        for C in [[i>=n//2 for i in range(n)],[color(n,i) for i in range(n)]]:
            checks.append(joincheck(n,C))
    print(json.dumps(dict(stripes=structural(),joins=checks,output_family=adversarial())))
