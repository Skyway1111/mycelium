"""Read the Wave 2 straight-line circuit into a topologically ordered Boolean DAG."""
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
INC = HERE.parent/'deco_w2_xoro_sub38_crusher'/'full.inc'


def read(path=INC):
    source = path.read_text()
    init, rest = source.split('void initialize() {')[1].split('void recover(')
    defs = {}
    for lhs,expr in re.findall(r'v\[(\d+)\] = (.+?);',init):
        mask = [0,0]
        for word, h in re.findall(r'out\[(\d+)\] & (0x[0-9a-f]+)',expr):
            mask[int(word)] = int(h,16)
        defs['v'+lhs] = ('obs',*mask)
    for i in range(41):
        defs['v'+str(256+i)] = ('bit',i)
    names = lambda s: re.sub(r'v\[(\d+)\]',r'v\1',s)
    state = re.findall(r'\(\((\w+)\.w\[block\]',names(rest.split('void stage')[0]))
    assert len(state)==128
    stages = rest.split('void stage')[1:][::-1]
    checks = []
    for d,stage in enumerate(stages):
        assert stage.startswith(str(d)+'(')
        rows = []
        for line in names(stage).splitlines():
            m = re.fullmatch(r'(?:const Slice )?([tv]\d+) = (~?)([tv]\d+)(?: ([|&^]) ([tv]\d+))?;',line)
            if m:
                lhs,inv,a,op,b=m.groups()
                defs[lhs] = (op,a,b) if op else ('~',a)
                assert a in defs and (not b or b in defs)
            elif line.startswith('if (prune)'):
                rows.append(re.search(r'~(\w+);',line)[1])
        checks.append(rows)
    return defs,checks,state


def specialize(defs, pair=None):
    # Negative edges implement complement. IDs 1 and -1 denote false and true.
    gates = [('invalid',), ('zero',)]
    ids = {}
    def intern(op):
        if op not in ids:
            ids[op]=len(gates)
            gates.append(op)
        return ids[op]
    remap = {}
    for name,(op,*xs) in defs.items():
        if op == 'obs':
            if pair:
                z = sum((x & y).bit_count() for x,y in zip(pair,xs)) & 1
                v = -1 if z else 1
            else:
                v = intern((op,*xs)) if any(xs) else 1
        elif op == 'bit':
            v = intern((op,*xs))
        elif op == '~':
            v = -remap[xs[0]]
        else:
            a,b = sorted(remap[x] for x in xs)
            if op == '|':
                a,b = -a,-b
                op = '&'
                inv = -1
            else:
                inv = 1
            if op == '^':
                inv *= (1 if a*b>0 else -1)
                a,b = abs(a),abs(b)
            if op == '&':
                if 1 in (a,b) or a == -b: v = 1
                elif a == -1 or a == b: v = b
                elif b == -1: v = a
                else: v = intern((op,*sorted((a,b))))
            else:
                if a == b: v=1
                elif a==1: v=b
                elif b==1: v=a
                else: v=intern((op,*sorted((a,b))))
            v *= inv
        remap[name]=v
    return gates,remap
