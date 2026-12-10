"""Recheck the imported two-lane transfer bound and compute the coarse-offset rates."""
from fractions import Fraction
from pathlib import Path
import json
import math

data=json.loads((Path(__file__).resolve().parent.parent/'xsetseed_astra_w3_wbridge'/'uniform.json').read_text())
weights=data['weights']
rho=Fraction(data['num'],data['den'])
ratios=[]
for state in range(1,16):
    for g in range(2):
        for h in range(2):
            destinations=[0]*4
            for c in range(4):
                if state>>c&1:
                    for x in range(2):
                        for y in range(2):
                            xx=x+g+(c&1)
                            yy=y+h+(c>>1)
                            label=(x^y)+2*((xx^yy)&1)
                            destinations[label]|=1<<((xx>>1)+2*(yy>>1))
            ratios.append(Fraction(sum(weights[s] for s in destinations),weights[state]))
assert max(ratios)==rho
p=91/128
s=10/64
exponent=p+(math.log2(rho)-1)*s
print(json.dumps(dict(transition_inequalities=len(ratios),rho=str(rho),p=p,q=1-p,s=s,
                      one_coarse_class_rate=exponent,lower_bits_threshold_for_113_over_128=p+exponent-113/128,
                      lower_bits_threshold_for_55_over_64=p+exponent-55/64,
                      rank_n_cut_mean=1),indent=2))
