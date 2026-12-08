import random,json
from common import basis,linear
M=(1<<64)-1
c=json.load(open('trail_verified.json'))[-1]
mx=int(c['x_mask'],16);pm=int(c['pivot_mask'],16)
available=[i for i in range(c['exact_low_width'],64) if not (pm|mx)>>i&1]
rank=12
piv=available[-rank:]
rng=random.Random(2000011)
for attempt in range(10000):
    R=[(1<<i)|rng.getrandbits(i) if i!=63 else M for i in piv]
    cols=[]
    for _ in R:
        v=rng.getrandbits(64)
        for i,row in zip(piv,R):
            if (row&v).bit_count()&1:v^=1<<i
        assert linear(R,v)==0
        cols.append(v)
    if len(basis(cols))<rank:continue
    B=[1<<i for i in range(64)]
    for row,col in zip(R,cols):
        for i in range(64):
            if col>>i&1:B[i]^=row
    weights=[b.bit_count() for b in B]
    cw=[sum(r>>i&1 for r in B) for i in range(64)]
    if min(weights+cw)>=20 and max(weights+cw)<=44:break
else:raise RuntimeError('search exhausted')
assert len(basis(B))==64 and len(basis(r^(1<<i) for i,r in enumerate(B)))==rank
from verify_trail import verify
v=verify(c,R,B)
assert v["certified_distinct_solutions"]==c["certified_distinct_solutions"]>>(rank-1)
print(json.dumps(dict(verified_constructions=v["verified_constructions"],B_rows=list(map(hex,B)),R_rows=list(map(hex,R)),U_columns=list(map(hex,cols)),pivots=piv,
                      rank_B_plus_I=rank,target=hex(mx),delta=c['delta'],D=c['D'],row_weights=weights,column_weights=cw,
                      certified_distinct_solutions=c['certified_distinct_solutions']>>(rank-1),random_seed=2000011,
                      search_attempt=attempt),indent=2))

