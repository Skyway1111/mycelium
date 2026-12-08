import json
import z3

u = z3.BitVec("u", 64)
g = 0x9e3779b97f4a7c15
v = u + g
d = (v ^ z3.LShR(v, 30)) - (u ^ z3.LShR(u, 30)) - g
for name, expr, expected in [
    ("below", d < -23610424336, z3.unsat), ("above", d > 25781699552, z3.unsat),
    ("minimum", d == -23610424336, z3.sat), ("maximum", d == 25781699552, z3.sat)
]:
    solver = z3.SolverFor("QF_BV")
    solver.add(expr)
    result = solver.check()
    assert result == expected
    print(json.dumps(dict(test=name, result=str(result), witness=solver.model()[u].as_long() if result == z3.sat else None)))
