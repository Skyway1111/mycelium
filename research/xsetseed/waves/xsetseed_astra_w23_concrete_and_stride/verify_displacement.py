"""Independent full seed enumeration on small words and bit-vector membership checks at width 64."""
import csv
from itertools import product
from random import Random
import sys
from displacement import counts, G, HERE, packed
from displacement_ranges import generate


def small():
    cases=points=0
    for a,r in ((3,1),(3,2),(4,3),(5,4)):
        n=2*a+r;mask=(1<<n)-1
        for g in (0,1,mask,G&mask,0x52a&mask):
            totals,roots,hist,steps=counts(n,a,g)
            observed=[set() for _ in totals]
            for u in range(mask+1):
                v=(u+g)&mask;x=u^(u>>a);y=v^(v>>a)
                for k,z in enumerate(observed):z.add((x % (1<<k),(y-v)-(x-u)))
            physical=[set() for _ in totals]
            rel=list(map(packed,hist))
            for d in range(1<<(a-r)):
                state=0
                for k,step in enumerate(steps):state=step[state][(d>>k)&1]
                for (x,l,h),value in roots.items():
                    if rel[state]&value:
                        delta=(h<<a)+(d<<r)+l
                        for k,z in enumerate(physical):z.add((x % (1<<k),delta))
            assert observed==physical
            cases+=1;points+=mask+1
    print('small-word sorted sets',cases,'forward seeds',points)


def native():
    sys.path.insert(0,str(HERE/'tmp'/'z3'))
    import z3
    _,tabs,_=generate()
    u=z3.BitVec('world',64);v=u+G
    x=u^z3.LShR(u,30);y=v^z3.LShR(v,30)
    rng=Random(230347);mask=(1<<64)-1
    solves=[z3.SolverFor('QF_BV') for _ in range(5)]
    queries=[]
    for width,tab in enumerate(tabs):
        f=1<<width
        for _ in range(64):
            idx=rng.randrange(len(tab));raw,res=divmod(idx,1024);intervals=tab[idx]
            if intervals:
                lo,hi=rng.choice(intervals)
                for q in (lo-1,lo,hi,hi+1):queries.append((width,raw,1024*q+res))
            queries.append((width,raw,rng.randrange(-1<<35,1<<35)))
        for _ in range(32):
            w=rng.getrandbits(64);v1=(w+G)&mask;raw=w^(w>>30);rh=v1^(v1>>30)
            queries.append((width,raw%(1<<width),(rh-v1)-(raw-w)))
    with (HERE/'displacement-sat.csv').open('w') as f:
        out=csv.writer(f,lineterminator='\n');out.writerow(['visible_bits','raw_low','delta','satisfiable','witness'])
        for width,raw,d in sorted(set(queries)):
            tab=tabs[width];q,z=divmod(d,1024)
            expected=any(a<=q<=b for a,b in tab[1024*raw+z])
            solver=solves[width];solver.push()
            solver.add(y-x-G==d)
            if width:solver.add(z3.Extract(width-1,0,x)==raw)
            result=solver.check();assert result in (z3.sat,z3.unsat)
            assert (result==z3.sat)==expected,(width,raw,d,expected,result)
            witness=''
            if result==z3.sat:
                w=solver.model()[u].as_long();v1=(w+G)&mask;rx=w^(w>>30);ry=v1^(v1>>30)
                assert (rx&((1<<width)-1))==raw and (ry-v1)-(rx-w)==d
                witness=hex(w)
            out.writerow((width,raw,d,int(expected),witness));solver.pop()
    print('native exact SAT/UNSAT comparisons',len(set(queries)))

if __name__=='__main__':
    small()
    if '--small' not in sys.argv:native()
