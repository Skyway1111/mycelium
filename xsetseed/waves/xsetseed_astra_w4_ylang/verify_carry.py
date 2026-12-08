from carry_bound import T
from carry_exact import certify
from rectangles import graph
from itertools import product
from random import Random
import json

rng=Random(383)
out=[]
for b in range(1,9):
    tests=list(product(range(1<<b),repeat=2)) if b<=3 else [(rng.randrange(1<<b),rng.randrange(1<<b)) for _ in range(5)]
    for g,h in tests:
        rows=graph(b,g,h)
        for x in range(1<<b):
            for y in range(1<<b):
                state=15
                for i in range(b):
                    state=T[2*(g>>i&1)+(h>>i&1)][state][(x>>i&1)+2*(y>>i&1)]
                assert bool(state)==bool(rows[x]>>y&1)
    out.append(dict(b=b,patterns=len(tests)))
certify()
print(json.dumps(out))
