"""Find a repeatable concrete local construction for arbitrary two periodic lanes."""
from argparse import ArgumentParser
from functools import cache
from math import lcm
from zipfile import ZipFile
from local import HERE,W19
from markers import degree,minimum
from midpoint import normalization
from census import budget

@cache
def index():
    out={}
    for name,kind in [('seams','seam'),('projected','projected')]:
        with (HERE/(name+'.txt')).open() as f:
            for line in f:
                L,s,t,*p=map(int,line.split());out.setdefault((L,s,t),(kind,p))
    return out

@cache
def catalog_bits(L):
    with ZipFile(W19/'patterns.zip') as z:return z.read(f'marker-{L}.bits')

@cache
def find(L,s,t):
    item=index().get((L,s,t))
    if item:return item
    if L==7:
        try:normalization(s,t,L)
        except ValueError:pass
        else:return 'midpoint',[]
    if L<=12:
        bit=(s<<L)|t
        if catalog_bits(L)[bit//8]>>(bit%8)&1:return 'marker',[minimum(L,s,t)[0]]
    else:
        N=1<<L;d=min(degree(L,(t-s)%N),degree(L,(-t-s-1)%N))
        if d**5<N*N:return 'marker',[d]
    if L>5*(2+budget(s,L)+budget(t,L)):return 'signed',[]
    return None

def search(first,second,maximum=16):
    p,q=len(first),len(second)
    if not p or not q or set(first+second)-{'0','1'}:raise ValueError('give binary strings least-significant site first')
    for start in range(lcm(p,q)):
        s=t=0
        for L in range(1,maximum+1):
            s|=int(first[(start+L-1)%p])<<(L-1);t|=int(second[(start+L-1)%q])<<(L-1)
            if L>=6 and (item:=find(L,s,t)):return start,L,s,t,item
    return None

if __name__=='__main__':
    p=ArgumentParser();p.add_argument('first');p.add_argument('second');a=p.parse_args();print(search(a.first,a.second))
