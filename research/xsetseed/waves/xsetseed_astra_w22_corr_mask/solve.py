"""Exact mask-run grids and the separated-numerator, multiband chart."""
import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "xsetseed_astra_w19_jointbridge"))
import bridge

bridge.HERE = HERE  # The two compiled dependencies live in this wave.
source = importlib.util.spec_from_file_location("wave21_bands", HERE.parent/"xsetseed_astra_w21_measure_bridge"/"solve.py")
aligned = importlib.util.module_from_spec(source)
source.loader.exec_module(aligned)
aligned.HERE = HERE


def low(bits):
    return (1 << bits) - 1


def grid_input(n, k, inv, pattern, relation):
    a, b = (30*n+32)//64, (27*n+32)//64
    cap, start, B = n-k, n-k-2*b, 1 << b
    noise = 2*low(n-a)
    rays = {}

    def add(c, radius):
        c = abs(bridge.center(c, 1 << cap))
        if radius and c:
            rays[c] = rays.get(c, 0) + radius

    i = 0
    while i < k:
        end = i+1
        while end < k and pattern[i] == pattern[end]:
            end += 1
        radius = low(end-i)
        a0 = inv << (start+i)
        if pattern[i]:
            add(a0*(1+pattern[i]*B), radius)
        elif relation:
            q, h = relation
            steps = radius//q
            e = bridge.center(inv*(q-B*h), B*B)
            noise += (abs(e) << (start+i))*steps
            add(a0, min(radius, q-1))
            add(a0*B, radius+abs(h)*steps)
        else:
            add(a0, radius)
            add(a0*B, radius)
        i = end
    return [cap, len(rays), -1, noise, *rays.values(), *rays]


def run_mask(spec, matrix, target, salt=1, span=None, rows=()):
    n, k, k1, k2, stride = (spec[key] for key in ("n","top","K1","K2","G"))
    b = (27*n+32)//64
    if not 12 <= n <= 64 or not k1 & k2 & 1 or not 0 < k <= min(b,n-2*b):
        raise ValueError("invalid word, units or untruncated top cut")
    windows = sorted([*(tuple(pair) for pair in spec.get("runs",[])),
                      *((i,1) for i in spec.get("positions",[]))])
    if any(p<0 or w<1 or p+w>k for p,w in windows) or any(
            p+w>j for (p,w),(j,_) in zip(windows,windows[1:])):
        raise ValueError("mask windows must be disjoint subintervals of the omitted digit")
    relation = spec.get("relation")
    if relation is not None and (len(relation) != 2 or relation[0] <= 0):
        raise ValueError("a retained relation needs a positive divisor")
    selections = [low(w)<<p for p,w in windows]
    masks = [(0,0)]
    for bits in selections:
        old=masks
        masks=[(known|bits,ones) for known,ones in old]+[(known|bits,ones|bits) for known,ones in old]
        if bits.bit_count()>1:
            masks+=old
    empty = (0,)*k
    ids, schedule = {empty: 0}, []
    for lk,left in masks:
        for rk,right in masks:
            eq = lk & rk & ~(left^right)
            pat = tuple((1-2*((left>>i)&1)) if eq>>i&1 else 0 for i in range(k))
            schedule.append(ids.setdefault(pat, len(ids)))
    inv = pow(k1,-1,1<<n)
    batch = [grid_input(n,k,inv,pattern,relation) for pattern in ids]
    encode = lambda row: " ".join(map(str,row)) + "\n"
    raw = subprocess.check_output([HERE/".lattice"],input="".join(map(encode,batch)),text=True)
    grids = [list(map(int,line.split())) for line in raw.splitlines()]
    assert len(grids) == len(batch)
    records = [[n,k1 & low(n),k2 & low(n),stride & low(n),k,n if span is None else span,
                salt,matrix,target,len(selections),*selections,len(grids)],
               *[[len(g)//2,*g] for g in grids],schedule,*rows]
    return subprocess.check_output([HERE/".mask"],input="".join(map(encode,records)),text=True)


def band_chart(spec):
    obj = dict(spec, kind="scalar")
    digits = sorted(obj.pop("digits"))
    if not digits or digits[0][0] != 0 or any(v < 0 or pos < 0 for pos,v in digits):
        raise ValueError("expected nonnegative separated numerator digits starting at zero")
    if any(pos+v.bit_length()>following for (pos,v),(following,_) in zip(digits,digits[1:])):
        raise ValueError("numerator digits overlap")
    obj["A"] = sum(value<<pos for pos,value in digits)
    return bridge.compile_chart(obj)


def aligned_chart(spec):
    lo, mid, hi = sorted(spec["digits"])
    if (lo[0]!=0 or not 0<mid[0]<hi[0] or hi[0]!=spec["step"] or
        any(v<0 for _,v in (lo,mid,hi)) or lo[1].bit_length()>mid[0] or mid[0]+mid[1].bit_length()>hi[0]):
        raise ValueError("expected two low numerator digits and one digit at the raw spacing")
    return dict(spec,kind="bands",A=lo[1]+(mid[1]<<mid[0]),C=hi[1])


def run_request(request):
    spec, rows, target = (request[key] for key in ("chart","rows","target"))
    n = spec["n"]
    if len(rows)!=n or any(len(row)!=2 or any(not isinstance(v,int) or not 0 <= v < 1<<n for v in row)
                            for row in rows) or not isinstance(target,int) or not 0 <= target < 1<<n:
        raise ValueError("expected n row-mask pairs and an n-bit target")
    if spec["kind"] == "mask":
        return run_mask(spec,"input",target,rows=rows)
    if spec["kind"] == "bands":
        return band_chart(spec).run("input",target,rows=rows)
    if spec["kind"] == "aligned":
        return aligned.run(aligned_chart(spec),rows,target)
    raise ValueError("expected a mask, aligned or bands chart")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",help="JSON file or - for standard input")
    source_name=parser.parse_args().input
    request=json.load(sys.stdin) if source_name=="-" else json.loads(Path(source_name).read_text())
    print(run_request(request),end="")
