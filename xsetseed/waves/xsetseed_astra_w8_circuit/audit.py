"""Check census identities, an independent forward scan and the native certificates."""
import csv
from collections import Counter,defaultdict
from itertools import groupby
from fibers import STRIDE,K1,NATIVE,TAP,energy,evalspace

def forward(n,mult):
    mask=(1<<n)-1
    a=(30*n+32)//64
    b=(27*n+32)//64
    q=(n-a)//2
    p=n-q
    def branch(u):
        v=u^(u>>a)
        y=K1*v&mask
        return v,(mult*(y^(y>>b)))&mask
    bins=defaultdict(list)
    for u in range(mask+1):
        v,l=branch(u)
        w,h=branch((u+STRIDE)&mask)
        bins[v% (1<<p),w%(1<<q)].append(l|(h<<n))
    hist=Counter()
    for xs in bins.values():
        hilbert=evalspace(xs,n)
        hist[len(xs),hilbert[min(1,len(hilbert)-1)]-1,energy(xs),hilbert[min(2,len(hilbert)-1)],len(hilbert)-1]+=1
    return hist

def main():
    stored={}
    for (ns,family),rows in groupby(csv.reader(open('census.csv')),key=lambda row:tuple(row[:2])):
        n=int(ns)
        hist=Counter()
        for row in rows:
            h,d,e,h2,sat,count=map(int,row[2:])
            assert d<=h-1 and d+1<=h2<=h and h2<=1+d+d*(d-1)//2
            assert (sat<=2)==(h2==h)
            assert e>=3*h*h-2*h and (e-(3*h*h-2*h))%24==0
            hist[h,d,e,h2,sat]+=count
        assert sum(key[0]*count for key,count in hist.items())==1<<n
        if n in (12,16):
            assert forward(n,NATIVE if family=='native' else TAP)==hist
        stored[n,family]=hist
    assert len(stored)==26
    for row in csv.DictReader(open('planted.csv')):
        n=int(row['n'])
        if n==64:continue
        hd=list(map(int,row['hilbert'].split('/')))
        key=(int(row['H']),int(row['affine_dimension']),int(row['energy']),hd[min(2,len(hd)-1)],len(hd)-1)
        assert stored[n,row['family']][key]>0
    for row in csv.reader(open('native64.csv')):
        assert tuple(map(int,row[2:5]))==(16202,108,3*16202**2-2*16202)
    print('26 complete censuses, four independent forward scans, all planted bin checks passed')

if __name__=='__main__':main()
