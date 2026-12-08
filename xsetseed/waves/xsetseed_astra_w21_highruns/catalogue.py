"""Certified costs and tables for all stored literal seam and row projections."""
from fractions import Fraction as Q
from functools import cache
from geometry import OLD
from local import gain,local_factor,proj_mom,seam_mom
from bounds import logq
from midpoint import normalization,shear
from literal import ten_bit_keys


@cache
def costs(kind,L,k,E):
    if kind=='arc':m=(Q(2558,1024),Q(2),Q(81856,1024**2))
    else:m=proj_mom(L,k,E) if kind=='projected' else seam_mom(L,k,E)
    left,right,area=(logq(x)[1] for x in m)
    side=(left+right)/2
    return min(gain(m)[0],-(3*side+area)/4),side,area,left-right


@cache
def patterns():
    lookup={}
    for path,kind in (('seams.txt','seam'),('projected.txt','projected')):
        for line in (OLD/path).read_text().splitlines():
            L,s,t,k,*other=map(int,line.split())
            good,E=other if kind=='seam' else (0,other[0])
            spec=(kind,k,good,E)
            price=costs(kind,L,k,E)[0]
            key=(L,s,t)
            if price>0 and (key not in lookup or price>lookup[key][0]):
                lookup[key]=(price,spec)
    spec=('arc',5,0,81856);price=costs('arc',10,5,81856)[0]
    for key in tuple(lookup):
        L,s,t=key
        if L!=10 or price<=lookup[key][0]:continue
        try:normalization(s,t,L)
        except ValueError:continue
        lookup[key]=(price,spec)
    return lookup


def factor(G,a,item,reverse):
    h,L,kind,k,good,E=item
    if kind=='arc':
        mask=(1<<L)-1;mx,my,active=normalization((G>>h)&mask,(G>>(a+h))&mask,L)
        left,right=ten_bit_keys()
        keys=[[left[x^mx] for x in range(mask+1)],[right[shear(x^my,L,active)] for x in range(mask+1)]]
        return [(h,L)],keys[::-1] if reverse else keys
    return local_factor(G,a,dict(kind=kind,blocks=[(h,L)],k=k,good=good,reverse=reverse))
