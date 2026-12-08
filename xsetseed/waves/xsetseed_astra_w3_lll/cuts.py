"""Audit separator sizes for the optional fixed-integer asymptotic family."""
import json
from pathlib import Path

def audit(n):
    a,b=(30*n+32)//64,(27*n+32)//64
    step=n//64;span=a//4//64
    group=[min(4,(i%step)//span) if span and i<64*step else 4 for i in range(n)]
    cuts=sum(x!=y for x,y in zip(group,group[1:]))
    def wires(s):return sum(group[i]!=group[i+s] for i in range(n-s))
    return dict(n=n,free_sizes=[group.count(j) for j in range(4)],outer=group.count(4),
        digit_boundaries=cuts,shift_a_wires_per_branch=wires(a),shift_b_wires_per_branch=wires(b),
        guessed_bits_upper=cuts*(2*64+2*64+1)+2*(wires(a)+wires(b)))
Path(__file__).with_name('cuts.json').write_text(json.dumps([audit(n) for n in (640,4096,65536,65599)],indent=1)+'\n')

