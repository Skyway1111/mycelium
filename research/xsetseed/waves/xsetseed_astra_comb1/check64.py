import csv
from pathlib import Path
from collections import defaultdict
from fullwidth import read

M=2**64-1;G=0x9e3779b97f4a7c15;K1=0xbf58476d1ce4e5b9;K2=0x94d049bb133111eb
def x(u):
    u&=M;y=K1*(u^(u>>30))&M
    return K2*(y^(y>>27))&M
plant,*B=map(int,Path('flag64').read_text().split())
linear=lambda v:sum(((v&r).bit_count()%2)<<i for i,r in enumerate(B))
t=x(plant)^linear(x(plant+G))
piv={}
for i,h in enumerate(B):
    l=1<<i
    while h:
        p=h.bit_length()-1
        if p not in piv:
            piv[p]=l,h;break
        pl,ph=piv[p];l^=pl;h^=ph
raw=[]
for r in read('slice_witnesses.csv'):
    w,h,d=[int(r[k]) for k in ('w','h','delta')]
    lft=w*K2&M;right=h*K2&M
    death=min([max(l.bit_length(),p+1) for p,(l,hm) in piv.items() if ((l&(lft^t)).bit_count()^(hm&right).bit_count())&1]+[65])
    raw.append((w,h,d,death))
for row in read('slicecheck.csv'):
    b,m=int(row['b']),int(row['m']);k=32+b;word=2**k-1;diff=2**m-1
    seen=set();eligible=set();accepted=set()
    for l,h,d,death in raw:
        key=l&word,h&word,d&diff
        seen.add(key)
        if k<=death:eligible.add(key)
        if k<death:accepted.add(key)
    assert (len(seen),len(eligible),len(accepted))==tuple(int(row[z]) for z in ('physical','visited','survive'))
print(f'Validated {len(raw)} scalar witnesses against all 165 prefix counts in the held-out full-width section.')

