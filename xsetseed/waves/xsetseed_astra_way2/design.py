"""Selected row spaces and complete linear certificates for prefix and coset traversals."""
from instance import *

def words_for(n):
    source = 'exact17.txt' if n==64 else f'words{n}.txt'
    return sorted((int(l,16)|(int(h,16)<<n) for h,l in map(str.split,(ROOT/source).read_text().splitlines())),key=lambda w:(w.bit_count(),w))

def window(rows,n,k):
    m=(1<<n)-1
    for p in range(n+1):
        a=(1<<p)-1
        q=short(rows,a|(a<<n))
        if len(q)>=k:return p,q[:k]

def families(n,k):
    rows,u=make(n);m=(1<<n)-1
    sp=[]
    for w in words_for(n):
        if len(basis(sp+[w]))>len(sp):sp.append(w)
        if len(sp)==k:break
    assert len(sp)==k
    b=systematic(rows,n,1)[:k]
    p,c=window(rows,n,k)
    return {'sparse':sp, 'lowH':b, 'window':c, 'dense':rows[:k]}

def echelon_hulls(rows,n):
    """Coefficient masks in known-coordinate quotient at each raw prefix depth."""
    m,a,b=parameters(n)
    previous,levels=[],[]
    for d in range(n+1):
        def unknown(w):
            if d==n:return 0
            p=max(0,d-a-b);left=w&m;right=w>>n
            if d>=a+b:
                hi=~((1<<(p+1))-1)
                return (left&hi)|((right&hi)<<n)|(((left^right)&(1<<p)))
            return w
        piv={};eligible=[]
        for w in rows:
            z=unknown(w)
            while z:
                i=z.bit_length()-1
                if i not in piv:
                    piv[i]=z,w
                    break
                a0,w0=piv[i];z^=a0;w^=w0
            if not z:eligible.append(w)
        new=[]
        for w in eligible:
            if len(basis(previous+[w]))>len(previous):previous.append(w);new.append(w)
        if new:levels.append((d,new))
    return levels

def direct_cosets(rows,n):
    """x_L = sum free directions plus one of 2^k particular solutions."""
    m=(1<<n)-1
    cols=[synd(1<<i,rows) for i in range(n)]
    piv={};free=[]
    for j,s in enumerate(cols):
        x=1<<j
        while s:
            p=s.bit_length()-1
            if p not in piv:piv[p]=(s,x);break
            a,b=piv[p];s^=a;x^=b
        if not s:free.append(x)
    unit=[]
    for j in range(len(rows)):
        s=1<<j;x=0
        while s:
            a,b=piv[s.bit_length()-1];s^=a;x^=b
        unit.append(x)
    assert len(free)+len(unit)==n
    return free,unit

def serialize(n, output=None, select=families, ks=None):
    m,a,b=parameters(n);rows,u=make(n)
    with (ROOT/(output or f'design{n}.txt')).open('w') as f:
        for k in (ks or (range(1,17) if n in (24,64) else KS)):
            for kind,qs in select(n,k).items():
                target=synd(pair(u,n),qs)
                print(kind,k,target,file=f)
                for w in qs:print(w&m,w>>n,file=f)
                levels=echelon_hulls(qs,n)
                print(len(levels),file=f)
                for dep,ws in levels:
                    print(dep,len(ws),synd(pair(u,n),ws),file=f)
                    for w in ws:print(w&m,w>>n,file=f)
                free,unit=direct_cosets(qs,n)
                print(*free,*unit,file=f)

if __name__=='__main__':
    for n in (12,16,20,24,64):serialize(n)
