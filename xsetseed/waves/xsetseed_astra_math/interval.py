#!/usr/bin/env python3
"""Check the modular covering certificate and scaled exact interval sumsets."""
from fractions import Fraction
from math import gcd
import json
from math_probe import Mixer, K1


def cover(n):
    m=Mixer(n); N=1<<n
    e1=2*((1<<(n-m.a))-1)
    e2=2*((1<<(n-m.b))-1)
    # A q-point approximating uniform grid, inside the first allowed window.
    z=Fraction(int(m.k1),N).limit_denominator(min(1<<(n-m.a),N-1))
    p,q=z.numerator,z.denominator
    err=abs(q*int(m.k1)-p*N)
    radius=(N+2*q-1)//(2*q)+err
    assert gcd(p,q)==1 and q-1<=e1
    ans={'n':n,'error_bounds':[e1,e2],'p':p,'q':q,'distance_numerator':err,
        'covering_radius_bound':radius,'guaranteed_full_cover':radius<=e2,
        'average_witnesses_per_residue':(2*e1+1)*(2*e2+1)/N}
    if n<=24:
        centers=sorted(set((i*int(m.k1))%N for i in range(-e1,e1+1)))
        gap=max(y-x for x,y in zip(centers,centers[1:]+[centers[0]+N]))
        ans['exact_max_cyclic_gap']=gap
        assert gap<=2*e2+1
    return ans


if __name__=='__main__':
    print(json.dumps([cover(n) for n in [16,20,24,64]],indent=2))

