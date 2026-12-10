"""Direct Tseitin SAT listing on a physical fiber. Count only completed queries as solved."""
import csv
import random
import sys
import numpy as np
from pysat.solvers import Solver
from fiber import run


def check(n, key, circuit, syndrome, membership, values, valid, planted):
    clauses=[[-1],[2]]
    for i in circuit.cone(syndrome+[membership]):
        if circuit.ops[i] is None:
            continue
        op,a,b=circuit.ops[i]
        c,a,b=i+1,a+1,b+1
        if op=='&':
            clauses.extend([[-c,a],[-c,b],[c,-a,-b]])
        else:
            clauses.extend([[-a,-b,-c],[a,b,-c],[a,-b,c],[-a,b,c]])
    clauses.append([membership+1])
    for name,target in [('planted',planted),('unplanted',random.Random(n+31415).getrandbits(n))]:
        roots=[]
        with Solver(name='cadical195',bootstrap_with=clauses) as solver:
            for j,w in enumerate(syndrome):
                solver.add_clause([(w+1) if target>>j&1 else -(w+1)])
            while True:
                remaining=5000-solver.accum_stats()['conflicts']
                if remaining<=0:
                    verdict=None
                    break
                solver.conf_budget(remaining)
                verdict=solver.solve_limited()
                if verdict is not True:break
                model=set(solver.get_model())
                z=sum((i+3 in model)<<i for i in range(circuit.q))
                assert valid[z] and int(values[z])==target and z not in roots
                roots.append(z)
                solver.add_clause([-(i+3) if z>>i&1 else i+3 for i in range(circuit.q)])
            stats=solver.accum_stats()
            oracle=list(np.flatnonzero(valid & (values==target)))
            if verdict is False:assert sorted(roots)==oracle
            yield n,key,name,len(clauses)+n,len(oracle),len(roots),('exhausted' if verdict is False else 'capped'),stats['conflicts'],stats['decisions']


if __name__=='__main__':
    writer=csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow('n key target clauses oracle_hits found status conflicts decisions'.split())
    for n in map(int, sys.argv[1:] or [*range(12,25),64]):
        for small in ([False,True] if n==64 else [False]):
            writer.writerows(run(n,small,check))
