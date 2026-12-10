"""Bit-blasted exact inverse; enumerate all models until UNSAT or the CPU-independent wall cap."""
import argparse, json, time
import z3
from model import K1, K2, G, dense, pair, parameters, project

def run(n, trial, cap, cube=0):
    mask,a,b = parameters(n)
    rows, planted = dense(n, trial)
    xl,xh = pair(planted,n)[-2:]
    t = project(xl|(xh<<n), rows)
    u = z3.BitVec('u', n)
    def branch(v):
        y = (v ^ z3.LShR(v,a))*K1
        return (y ^ z3.LShR(y,b))*K2
    output = z3.Concat(branch(u+G), branch(u))
    s = z3.SolverFor('QF_BV')
    for i,r in enumerate(rows):
        bits = [z3.Extract(j,j,output) for j in range(2*n) if r>>j&1]
        while len(bits)>1:
            bits = [a^b for a,b in zip(bits[::2],bits[1::2])] + (bits[-1:] if len(bits)%2 else [])
        s.add(bits[0] == (t>>i&1))
    if cube:
        s.add(z3.LShR(u, n-cube) == planted>>(n-cube))
    start = time.monotonic()
    answers = []
    while True:
        left = cap-(time.monotonic()-start)
        if left <= 0:
            result = 'deadline'
            break
        s.set(timeout=max(1,int(1000*left)))
        result = str(s.check())
        if result != 'sat':
            break
        val = s.model()[u].as_long()
        x,y = pair(val,n)[-2:]
        assert project(x|(y<<n),rows) == t
        answers.append(val)
        s.add(u != val)
    return dict(n=n,trial=trial,planted=planted,cube=cube,status=result,seconds=time.monotonic()-start,
                solutions=answers,stats=dict(list(s.statistics())),version=z3.get_version_string())

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('n',type=int); p.add_argument('trial',type=int); p.add_argument('cap',type=float)
    p.add_argument('--cube',type=int,default=0)
    a=p.parse_args()
    print(json.dumps(run(a.n,a.trial,a.cap,a.cube)))
