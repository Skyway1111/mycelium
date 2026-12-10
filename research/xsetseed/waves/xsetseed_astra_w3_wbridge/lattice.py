"""Exact LLL and three dual characters of the scaled window lattice."""
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path
from math import prod
import json
K1=0xbf58476d1ce4e5b9
def dot(x,y):return sum(a*b for a,b in zip(x,y))
def orth(rows):
    unit=[];coeff=[]
    for row in rows:
        mu=[F(dot(row,v),dot(v,v)) for v in unit]
        unit.append([a-sum(c*v[i] for c,v in zip(mu,unit)) for i,a in enumerate(row)])
        coeff.append(mu)
    return unit,coeff
def lll(rows):
    i=1
    while i<len(rows):
        for j in reversed(range(i)):
            _,mu=orth(rows);q=round(mu[i][j])
            rows[i]=[a-q*b for a,b in zip(rows[i],rows[j])]
        v,mu=orth(rows)
        if dot(v[i],v[i])>=(F(3,4)-mu[i][i-1]**2)*dot(v[i-1],v[i-1]):
            i+=1
        else:
            rows[i],rows[i-1]=rows[i-1],rows[i];i=max(1,i-1)
    return rows
def det(m):
    if len(m)==1:return m[0][0]
    return sum((-1)**i*x*det([r[:i]+r[i+1:] for r in m[1:]]) for i,x in enumerate(m[0]))
def signed(x,m):return (x+m//2)%m-m//2
def config(n,k):
    a=(30*n+32)//64;b=(27*n+32)//64
    m=1<<(n-k); clear=(1<<n)-1; widths=[2*((1<<(n-a))-1)];p=[1]
    for j in range(0,n,b):
        s=max(0,n-k-j);w=(1<<(n-j-s))-1
        clear&=~(w<<s)
        if j:
            widths.append(w);p.append((pow(K1,-1,m)<<s)%m)
    dim=len(p);den=prod(widths);scales=[den//v for v in widths]
    rows=[[m]+[0]*(dim-1)]+[[-p[i]]+[int(i==j) for j in range(1,dim)] for i in range(1,dim)]
    red=lll([[a*b for a,b in zip(row,scales)] for row in rows])
    basis=[[v//s for v,s in zip(row,scales)] for row in red];dt=det(basis)
    assert abs(dt)==m
    dual=[]
    for i in range(dim):
        replace=[r[:] for r in basis];replace[i]=[1]+[0]*(dim-1)
        q=signed(det(replace)*(m//dt),m)
        radii=[abs(signed(q*c,m))*h for c,h in zip(p,widths)]
        dual.append((q%m,min(sum(radii),m//2)))
    return dict(n=n,k=k,m=m,clear=clear,p=p,widths=widths,basis=basis,dual=dual)
if __name__=='__main__':
    records=[config(n,k) for n in [*range(12,29),64] for k in (range(1,11) if n==64 else range(1,4))]
    Path('lattice.json').write_text(json.dumps(records,indent=1)+'\n')
    with open('lattice.inc','w') as f:
        for r in records:
            fmt=lambda x:str(x)+'ull'
            f.write('{%d,%d,%s,{{%s}}},\n'%(r['n'],r['k'],fmt(r['clear']),','.join('{%s,%s}'%(fmt(q),fmt(h)) for q,h in r['dual'])))
    for r in records:
        if r['n']==64:print(r['k'],[(signed(q,r['m']),round(h/r['m'],5)) for q,h in r['dual']])
