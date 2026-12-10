"""Integer certificate for the fixed-leaf density recurrence at every depth."""
from fractions import Fraction
from pathlib import Path
import json,sys
sys.dont_write_bytecode=True
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'xsetseed_astra_w3_lll'))
from coupling import transfer
T=transfer(2)
states={1}
while (extended:=states.union(*(T(s) for s in states)))!=states:
    states=extended
v=[dict.fromkeys(states,1)]
for _ in range(3):
    v.append({s:sum(w*v[-1][t] for t,w in T(s).items()) for s in states})
assert len(states)==14 and all(v[3][s]==18*v[2][s]-68*v[1][s] for s in states)
assert v[1][1]==8 and v[2][1]==96
counts=[1,8,96]
for r in range(3,65): counts.append(18*counts[-1]-68*counts[-2])
for row in map(json.loads,(root/'spectrum.jsonl').read_text().splitlines()):
    r=row['r']
    assert Fraction(counts[r],16**r)==Fraction(row['edges'],row['ordered_pairs'])
print('14 exact state identities; all five independent Fourier counts agree.')
