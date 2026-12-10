"""Independent fixed-increment integer image and boundary-carry checks."""
from itertools import product
from collections import Counter
from prefix import letter
import json


def images(d,r):
    D=1<<r; e=len(d)
    by_mask={1:1}
    for j in range(r):
        bits=sum((value>>j&1)<<i for i,value in enumerate(d))
        states=Counter()
        for a,b in product(range(0,1<<e,2),repeat=2):
            matrix=letter(e,a,b,bits)
            for state,freq in by_mask.items():
                nxt=0
                for i,t in enumerate(matrix):
                    if state>>i&1: nxt|=t
                if nxt: states[nxt]+=freq
        by_mask=states
    count=sum(s.bit_count()*w for s,w in by_mask.items())
    seen=set()
    for x in product(range(D),repeat=e):
        y=[(v+delta)%D for v,delta in zip(x,d)]
        signature=tuple(v^x[0] for v in x[1:])+tuple(v^y[0] for v in y[1:])+tuple(a>b for a,b in zip(x,y))
        seen.add(signature)
    assert count==len(seen)
    return count


if __name__=="__main__":
    for row in map(json.loads,open("signed.jsonl")):
        e,r=row["lanes"],row["r"]
        if r>3: continue
        assert max(images(d,r) for d in product(range(1<<r),repeat=e))==row["max_images"]
        print(json.dumps(dict(lanes=e,width=r,increments=1<<(e*r),left_word_tuples=1<<(2*e*r),matched=True)))
