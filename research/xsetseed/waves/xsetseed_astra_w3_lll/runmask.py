"""Streaming exact solver for the fixed-integer, growing-width family."""
import argparse
import itertools
from pathlib import Path
import json

K1=0xbf58476d1ce4e5b9
K2=0x94d049bb133111eb
G=0x9e3779b97f4a7c15

def runs(x,n):
    return 1+((x^(x>>1))&((1<<(n-1))-1)).bit_count()

def mask_stream(n,max_runs):
    allbits=(1<<n)-1
    for k in range(min(n,max_runs)):
        for cuts in itertools.combinations(range(1,n),k):
            mask=0
            for cut in cuts:mask^=(allbits<<cut)&allbits
            yield mask
            yield allbits^mask

def solve(rows,n,K1=K1,K2=K2,G=G):
    m=(1<<n)-1;a,b=(30*n+32)//64,(27*n+32)//64
    i1,i2=pow(K1,-1,1<<n),pow(K2,-1,1<<n)
    def f(u):
        u&=m;y=((u^(u>>a))*K1)&m
        return ((y^(y>>b))*K2)&m
    def unshift(x,s):
        while s<n:x^=x>>s;s*=2
        return x
    def image(x,cols):
        y=0
        while x:
            bit=x&-x;y^=cols[bit.bit_length()-1];x^=bit
        return y
    cols=[sum((((l^h)>>j)&1)<<i for i,(l,h,t) in enumerate(rows)) for j in range(n)]
    hcols=[sum(((h>>j)&1)<<i for i,(l,h,t) in enumerate(rows)) for j in range(n)]
    target=sum(t<<i for i,(l,h,t) in enumerate(rows))
    piv=[None]*n;kernel=[]
    def reduce(v,x):
        while v:
            i=v.bit_length()-1
            if piv[i] is None:break
            y,r=piv[i];v^=y;x^=r
        return v,x
    for j,v in enumerate(cols):
        v,x=reduce(v,1<<j)
        if v:piv[v.bit_length()-1]=(v,x)
        else:kernel.append(x)
    R=4*(G.bit_length()+2)*(K1.bit_length()+2)*(K2.bit_length()+2)
    for delta in mask_stream(n,R):
        fail,x=reduce(target^image(delta,hcols),0)
        if fail:continue
        for j in range(1<<len(kernel)):
            if j:x^=kernel[(j&-j).bit_length()-1]
            u=unshift(unshift((x*i2)&m,b)*i1&m,a)
            if f(u+G)==(x^delta):yield u


def audit():
    root=Path(__file__).resolve().parent
    records=[]
    for k in range(1,20,2):
        for w in range(1,7):
            m=(1<<w)-1
            for cl,ch in itertools.product(range(k),repeat=2):
                for v in range(m+1):
                    l=(k*v+cl)&m
                    for toggle in (0,1):
                        h=(k*(m^v if toggle else v)+ch)&m
                        delta=ch+cl-k+1 if toggle else ch-cl
                        base=(m^l) if toggle else l
                        assert h==(base+delta)&m
                        assert runs(h^l,w)<=k.bit_length()+2
    for sample in (0,1):
        rows=[tuple(int(x,16) for x in l.split()) for l in (root/f'example{sample}.txt').read_text().splitlines()]
        actual=sorted(solve(rows,12))
        expected=next(c['solutions'] for c in json.loads((root/'filechecks.json').read_text()) if c['target']==sum(t<<j for j,(a,b,t) in enumerate(rows)))
        assert actual==expected
        records.append(dict(example=sample,seeds=actual))
    print(json.dumps(dict(segment_audit='widths 1..6, all odd K<=19, all carries, words and polarities',files=records)))

if __name__=='__main__':
    import sys
    if len(sys.argv)==1:audit()
    else:
        path=Path(sys.argv[1]);rows=[tuple(int(x,16) for x in l.split()) for l in path.read_text().splitlines()]
        for u in solve(rows,len(rows)):print(f'{u:x}')

