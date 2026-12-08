"""Linear coordinates and majority gates, with independent symbolic observation bits."""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent / "deco_w1_xoro_bridge"))
from model import linear_states
from cuda_graph import GUESS

def full_model(packed):
    n = 4 if packed else 2
    dim = 128 + 128*n
    names, gates, equations = {}, [], []
    for k, (lo, hi) in enumerate(linear_states(n)):
        ca, cb = [[1 << (128 + 128*k + offs + i) for i in range(64)] for offs in (0, 64)]
        inner = [lo[i] ^ hi[i] ^ (ca[i-1] if i else 0) for i in range(64)]
        for i in range(64):
            a, b = (ca[i-1] if i else 0), (cb[i-1] if i else 0)
            r = inner[(i-17)%64]
            if not packed or i >= 32+k%2:
                equations.append((lo[i] ^ r ^ b, 1 << (64*k+i)))
            for x,y,c,d in ((lo[i],hi[i],a,ca[i]),(lo[i],r,b,cb[i])):
                # w = u AND v, with u=x^c, v=y^c, w=d^c.
                gates.append((x^c,y^c,d^c))
            for key, val in zip(('lo','hi','ca','is','cb'),(lo[i],hi[i],ca[i],inner[i],cb[i])):
                names[f'S{k+1}_{key}[{i}]'] = val
    return dim, names, gates, equations

def bitids(x):
    while x:
        b = x & -x
        yield b.bit_length()-1
        x ^= b

class Basis:
    def __init__(self):
        self.piv = {}
    def reduce(self, row):
        expr = 0
        while row and (p := self.piv.get(row.bit_length())) is not None:
            row ^= p[0]
            expr ^= p[1]
        return row,expr
    def add(self,row,expr):
        row, val = self.reduce(row)
        if row:
            self.piv[row.bit_length()] = row, expr^val
        return row, expr^val

def setup(packed):
    dim,names,gates,eq = full_model(packed)
    forms, index = [], {}
    def intern(x):
        if x not in index:
            index[x] = len(forms)
            forms.append(x)
        return index[x]
    ids = {s:intern(x) for s,x in names.items()}
    groups = [[intern((u if m&1 else 0)^(v if m&2 else 0)^(w if m&4 else 0)) for m in range(1,8)] for u,v,w in gates]
    for i in range(128):
        intern(1<<i)
    return dim,eq,forms,ids,groups

def export(packed):
    dim,eq,forms,ids,groups = setup(packed)
    basis = Basis()
    for row,val in eq:
        basis.add(row,val)
    def canonical(x):
        side=0
        for bit in sorted(basis.piv,reverse=True):
            if x & (1 << (bit-1)):
                a,b=basis.piv[bit]
                x ^= a
                side ^= b
        return x,side
    rows,offsets=zip(*map(canonical,forms))
    (HERE/("packed.offset" if packed else "full.offset")).write_text("\n".join(" ".join(str((x>>(64*k))&((1<<64)-1)) for k in range(4)) for x in offsets)+"\n")
    bits = list(bitids(__import__('functools').reduce(int.__or__,rows)))
    lines = [f'{len(forms)} {len(bits)} {len(groups)} {len(ids)}']
    for i in bits:
        lines.append(' '.join(str(j) for j,r in enumerate(rows) if (r>>i)&1))
    lines += [' '.join(map(str,g)) for g in groups]
    lines.append(' '.join(map(str,ids.values())))
    if packed:
        from model import trace
        from window import decode
        records = trace(0, 0)
        lookup = {x:i for i,x in enumerate(forms)}
        guesses = []
        def oracle(kind, key):
            if kind == 'carry':
                k, word, i = key
                guesses.append(ids[f'S{k+1}_{word}[{i}]'])
            else:
                guesses.append(lookup[key])
            return 0
        decode([0]*4,oracle)
    else:
        guesses = [ids[k] for k in GUESS]
    lines.append(' '.join(map(str, guesses)))
    (HERE/('packed.model' if packed else 'full.model')).write_text('\n'.join(lines)+'\n')

if __name__=='__main__':
    export(False)
    export(True)
