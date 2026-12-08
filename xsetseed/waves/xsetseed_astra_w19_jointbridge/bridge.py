"""Compile scalar and two-limb joins, including triangular changes of generators."""
import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent


def mask(w):
    return (1 << w) - 1


def band(s, w):
    return mask(w) << s


def center(z, m):
    return (z + m // 2) % m - m // 2


def runs(bits):
    while bits:
        start = (bits & -bits).bit_length() - 1
        v = bits >> start
        width = (v ^ (v + 1)).bit_length() - 1
        yield start, width
        bits ^= band(start, width)


def closure(bits, b):
    result = 0
    while bits:
        result |= bits
        bits >>= b
    return result


def resolve(spec):
    """Read the literal digits or find signed certificates in the supplied integer boxes."""
    spec = dict(spec)
    n = spec["n"]
    b = (27*n+32)//64
    B, N = 1<<b, 1<<n
    I, J = pow(spec["K1"], -1, N), pow(spec["K2"], -1, N)
    if "scalar_search" in spec:
        box = spec["scalar_search"]
        m = 1<<box["p"]
        pair = next(((d, center(d*J,m)) for d in range(1,box["den"]+1,2)
                     if abs(center(d*J,m))<=box["residual"]), None)
        if pair is None:
            raise ValueError("no scalar certificate in the specified box")
        spec["d"], spec["A"] = pair
    if "digit_precision" in spec:
        p = spec["digit_precision"]
        if not b < p <= 2*b:
            raise ValueError("two-limb precision")
        spec["A"] = center(J,B)
        spec["C"] = center((J-spec["A"])//B,1<<(p-b))
    if "tilt_search" in spec:
        cap=n-max(side["top"] for side in spec["sides"])
        starts={side["bands"][0][0] for side in spec["sides"]}
        if len(starts)!=1:
            raise ValueError("a common normalized modulus is required for search")
        m=1<<(cap-starts.pop())
        relations=[]
        for box in spec["tilt_search"]:
            pivot=box["pivot"]
            if pivot not in ("u","v"):
                raise ValueError("search requires an upper pivot")
            a,c=(spec["A"],spec["C"]) if pivot=="u" else (spec["C"],spec["A"])
            def signed(radius):
                return range(-radius,radius+1)
            def matches():
                for q in range(box.get("qmin",1),box["qmax"]+1):
                    for p in signed(box.get("cross",0)):
                        for h in signed(box.get("high",0)):
                            for d in signed(box["main"]):
                                if abs(center(I*(B*(q*c-p*a-h)-d),m))<=box["residual"]:
                                    yield q,p,h,d
            found=next(matches(),None)
            if found is None:
                raise ValueError("no upper certificate in the specified box")
            q,p,h,d=found
            dest=dict(main=d,high=h)
            if p:dest["v" if pivot=="u" else "u"]=p
            relations.append(dict(pivot=pivot,Q=q,into=dest))
        spec["relations"]=relations+spec.get("relations",[])
    if "first_scalar_search" in spec:
        box=spec["first_scalar_search"]
        m=1<<box["p"]
        start=max(1,box.get("denmin",1))|1
        den=next((v for v in range(start,box["den"]+1,2)
                  if abs(center(v*I,m))<=box["residual"]),None)
        if den is None:
            raise ValueError("no first-inverse certificate in the specified box")
        spec["relations"]=[*spec.get("relations",[]),dict(pivot=box["pivot"],Q=den)]
    return spec


@dataclass
class Compiled:
    n: int
    cap: int
    header: list
    sides: list
    holes: list
    noise: int
    rays: list

    def run(self, matrix, target, salt=1, active=None, rows=()):
        active = active or [mask(self.n)] * 2
        d = len(self.rays)
        query = [self.cap, d, -1, self.noise, *[r for _, r in self.rays],
                 *[c for c, _ in self.rays]]
        reduced = subprocess.check_output([HERE / ".lattice"], text=True,
                                          input=" ".join(map(str, query)) + "\n")
        lines = [self.header, *self.sides, [d + 1, reduced.strip()],
                 [matrix, target, salt, *active], *rows]
        data = "".join(" ".join(map(str, line)) + "\n" for line in lines)
        return subprocess.check_output([HERE / ".bridge"], text=True, input=data)


def compile_chart(spec):
    spec=resolve(spec)
    n, K1, K2, G = (spec[k] for k in ("n", "K1", "K2", "G"))
    if not 12 <= n <= 64 or not K1 & K2 & 1:
        raise ValueError("width or multiplier")
    N = 1 << n
    I, J = pow(K1, -1, N), pow(K2, -1, N)
    a, b = (30 * n + 32) // 64, (27 * n + 32) // 64
    B = 1 << b
    scalar = spec["kind"] == "scalar"
    if not scalar and spec["kind"] != "limbs":
        raise ValueError("unknown chart")
    d, A, C = spec.get("d", 1), spec["A"], spec.get("C", 0)
    if not (0 < d < 1 << 60 and d & A & 1) or max(abs(A), abs(C)) >= 1 << 60:
        raise ValueError("invalid signed coefficients")
    if not scalar and d != 1:
        raise ValueError("two-limb chart requires literal digits")
    sides = spec["sides"]
    if len(sides) != 2 or any(not 0 <= side["top"] < n for side in sides):
        raise ValueError("one top width per branch")
    cap = n - max(side["top"] for side in sides)
    m = 1 << cap
    Q, Qv = spec.get("index", 1), spec.get("index_v", 1)
    equal = not scalar and A == C
    relations = spec.get("relations", [])
    if min(Q,Qv)<1 or Q*Qv>=1<<64 or (Qv!=1 and equal) or (scalar and Q*Qv!=1):
        raise ValueError("native upper residue alphabets")
    indexed={}
    for name,den in (("u",Q),("v",Qv)):
        if den==1:continue
        for j,rel in enumerate(relations):
            if name in rel.get("into",{}):
                raise ValueError("an indexed raw pivot must precede incoming displacements")
            if rel["pivot"]==name:
                if rel["Q"]!=den:raise ValueError("indexed divisor differs from the pivot")
                indexed[j]=name
                break
        else:raise ValueError("indexed upper digit has no pivot")
    noise = 2 * mask(n - a)
    rays, encodings, masks = Counter(), [], []
    for side in sides:
        bands = side["bands"]
        if not bands or any(w <= 0 or s < 0 or s + w > cap for s, w in bands):
            raise ValueError("lower raw window")
        s = bands[0][0]
        U = [mask(w) for _, w in bands]
        raw = band(n - side["top"], side["top"])
        for pos, width in bands:
            if raw & band(pos, width):
                raise ValueError("overlapping raw holes")
            raw |= band(pos, width)
        masks.append(raw)
        coefficients, radii = {}, Counter()
        pre = band(cap, n - cap)
        desc = [side["top"], len(bands)]
        if scalar:
            if Q != 1 or s < n - b or (d * J - A) % (1 << (cap - s)):
                raise ValueError("scalar precision or upper-copy assumption")
            previous = s
            for j, ((pos, width), u) in enumerate(zip(bands, U)):
                z = u // d
                spread = abs(A) * z
                L = min(cap - pos, max(0, (max(1, spread) - 1).bit_length()))
                if pos < previous:
                    raise ValueError("overlapping retained pre-shift windows")
                previous = pos + L
                desc.extend([pos, width, L])
                pre |= band(pos, L)
                coefficients[f"z{j}"] = (I * A) << pos
                radii[f"z{j}"] = z
            low = s
        else:
            if len(bands) != 2 or bands[1][0] != s+b or not 0 < cap-s-b <= b:
                raise ValueError("two aligned limbs with a possibly shortened upper limb")
            if (J - A - B*C) % (1 << (cap-s)):
                raise ValueError("incorrect two-limb certificate")
            carry = (abs(A)*U[0] + B-1)//B
            spread = max(abs(A)*U[0], abs(C)*U[0]+abs(A)*U[1]+carry)
            correction = max(0, n - (s+2*b))
            L = min(b, max(correction, (max(1, spread)-1).bit_length()))
            for j, (pos, width) in enumerate(bands):
                length = min(cap-pos, L) if j else L
                pre |= band(pos, length)
                desc.extend([pos, width, length])
            low = s+b
            high = I << low
            coefficients.update(u=high*C, v=high*A, high=high)
            radii["high"] = carry + mask(correction)
            radii["u"] = sum(U) if equal else U[0]
            radii["v"] = 0 if equal else U[1]
        encodings.append(desc)
        lost = closure(pre, b) & mask(low)
        protected={s} if not scalar else set()
        for rel in relations:
            for key in (rel["pivot"],*rel.get("into",{})):
                if key.startswith("bit"):
                    protected.add(int(key[3:]))
        for pos, width in runs(lost):
            edges=[pos,*sorted(k for k in protected if pos<k<pos+width),pos+width]
            for start,end in zip(edges,edges[1:]):
                key = f"bit{start}"
                coefficients[key] = I << start
                radii[key] = mask(end-start)
        # Named targets may receive a displacement even for a zero-width old ray.
        coefficients["main"] = I << s
        if not scalar:
            radii["main"] += radii.pop(f"bit{s}", 0)
        coefficients["spill"] = I
        if s:
            radii["spill"] += radii.pop("bit0", 0)
        for j, rel in enumerate(relations):
            pivot, den = rel["pivot"], rel["Q"]
            dest = rel.get("into", {})
            if den <= 0 or pivot not in coefficients or pivot in dest:
                raise ValueError("bad triangular relation")
            c = coefficients[pivot]
            v = radii.pop(pivot, 0)
            steps = v // den
            if j not in indexed:
                name = f"rem{j}"
                coefficients[name] = c
                radii[name] = min(v, den-1)
            err = den*c
            for key, tilt in dest.items():
                err -= tilt*coefficients[key]
                radii[key] += abs(tilt)*steps
            noise += abs(center(err, m))*steps
        for key, rad in radii.items():
            coef = abs(center(coefficients[key], m))
            if coef and rad:
                rays[coef] += rad
    header = [n, cap, int(not scalar), K1 % N, K2 % N, G % N, d, A, C, Q, Qv, int(equal)]
    return Compiled(n, cap, header, encodings, masks, noise, sorted(rays.items()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path, help="JSON with chart, rows and target (integer words)")
    req = json.loads(parser.parse_args().input.read_text())
    chart = compile_chart(req["chart"])
    rows = req["rows"]
    if len(rows) != chart.n or any(len(v) != 2 for v in rows):
        raise ValueError("one pair of row masks per binary observation bit")
    print(chart.run("input", req["target"], rows=rows), end="")


if __name__ == "__main__":
    main()
