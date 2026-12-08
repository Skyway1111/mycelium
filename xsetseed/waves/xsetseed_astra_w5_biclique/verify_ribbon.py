"""Verify the invariant polytope and all powers using only integer arithmetic."""
from itertools import combinations,product
from math import gcd
import json
from pathlib import Path

def mv(A,x): return tuple(sum(a*b for a,b in zip(row,x)) for row in A)
def mul(A,B): return tuple(tuple(sum(a*b for a,b in zip(row,col)) for col in zip(*B)) for row in A)
def sub(x,y):return tuple(a-b for a,b in zip(x,y))
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def cross(x,y):return (x[1]*y[2]-x[2]*y[1],x[2]*y[0]-x[0]*y[2],x[0]*y[1]-x[1]*y[0])

def verify():
    c=json.loads(Path(__file__).with_name('carry_polytope.json').read_text())
    V=[tuple(z) for z in c['vertices']]; scale=c['scale']
    assert (scale,scale,scale) in V and all(tuple(-i for i in v) in V for v in V)
    facets=set()
    for x,y,z in combinations(V,3):
        a=cross(sub(y,x),sub(z,x))
        if not any(a):continue
        d=dot(a,x)
        if d<0:
            a=tuple(-b for b in a);d=-d
        if any(dot(a,v)>d for v in V):continue
        assert d>0
        g=gcd(*a,d);facets.add(tuple(j//g for j in (*a,d)))
    assert len(facets)>=4
    # Full dimension, so all bounding facets contain three independent vertices.
    assert any(dot(cross(V[0],y),z) for y,z in combinations(V[1:],2))
    P=((0,200,0),(50,0,150),(59,0,141)); powers=[P]
    for _ in range(3):powers.append(mul(P,powers[-1]))
    for i,j in product(range(3),repeat=2):
        assert powers[3][i][j] == 9*200**2*powers[0][i][j]+50*200*powers[1][i][j]+141*powers[2][i][j]
    for j,A in enumerate(powers[:3],1):
        for v in V:
            x,y,z=mv(A,v)
            for *a,d in facets:
                assert 5*dot(a,(-x,y,z))<=3*200**j*d
    pi=(59,59,150)
    assert mv(tuple(zip(*P)),pi)==tuple(200*x for x in pi)
    assert max(abs(dot(pi,v)) for v in V)==sum(pi)*scale
    return dict(vertices=len(V),facets=len(facets),denominator=scale,rho='3/5',
                gap_powers=3,stationary_numerators=pi)
if __name__=='__main__': print(json.dumps(verify()))
