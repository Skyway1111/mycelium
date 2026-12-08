"""Compile the carry intervals, retained coefficients and cyclic grid for a supplied mixer."""
import functools
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "xsetseed_astra_w19_jointbridge"))
import bridge

bridge.HERE = HERE
mask, band, center, closure, runs = bridge.mask, bridge.band, bridge.center, bridge.closure, bridge.runs
PROD = (0xbf58476d1ce4e5b9, 0x94d049bb133111eb, 0x9e3779b97f4a7c15)


@functools.cache
def grid(cap, noise, rays):
    mod = 1 << cap
    fields = [cap, len(rays), -1, noise, *(r for _, r in rays), *(c % mod for c, _ in rays)]
    values = subprocess.check_output([HERE / ".lattice"], text=True, input=" ".join(map(str, fields))+"\n")
    v = list(map(int, values.split()))
    return tuple(zip(v[::2], v[1::2]))


def components(start, terms, zmax, cap):
    """Merge overlapping product intervals. A saturated final interval has no outgoing carry."""
    groups = []
    for offset, value in sorted(terms):
        if not value or start+offset >= cap or not zmax:
            continue
        pos = start+offset
        if groups and pos < groups[-1][0]+groups[-1][1]:
            old, _, acc = groups.pop()
            value = acc+(value << (pos-old))
            pos = old
        if value:
            width = min(cap-pos, max(1, (abs(value)*zmax-1).bit_length()))
            groups.append((pos, width, value))
    if any(abs(a) >= 1 << 60 for _, _, a in groups):
        raise ValueError("native signed digit capacity")
    return groups


def discover_digits(J,p,offsets,radii,max_den):
    if not offsets or offsets[0]!=0 or sorted(set(offsets))!=offsets or offsets[-1]>=p or len(offsets)!=len(radii):
        raise ValueError("ordered digit positions starting at zero")
    for d in range(1,max_den+1,2):
        value=d*J
        terms=[]
        for s,end,radius in zip(offsets,[*offsets[1:],p],radii):
            digit=center(value,1<<(end-s))
            if abs(digit)>radius:break
            terms.append((s,digit))
            value=(value-digit)>>(end-s)
        else:return d,terms
    raise ValueError("no separated-digit certificate in the supplied boxes")


def compile_sparse(spec):
    n, k, K1, K2 = (spec[v] for v in ("n", "top", "K1", "K2"))
    if not 12 <= n <= 64 or not 0 <= k < n or not K1 & K2 & 1:
        raise ValueError("word, cut or multiplier")
    N = 1 << n
    I, J = pow(K1, -1, N), pow(K2, -1, N)
    a, b = (30*n+32)//64, (27*n+32)//64
    c = n-k
    noise, sides = 2*mask(n-a), []
    ranges, errors = [], []
    relations=spec.get("relations",[])
    if "first_search" in spec:
        box=spec["first_search"]
        q,h=discover_first(I,b,box["max_q"],box["max_e"])
        start=c-2*b
        relations=[(start,q,[(start+b,h)]),*relations]
    for side in spec["sides"]:
        if "digit_search" in side:
            box=side["digit_search"]
            d,terms=discover_digits(J,c-side["start"],box["offsets"],box["radii"],box["max_den"])
            side=dict(side,d=d,terms=terms)
        s, width, d, high = (side[v] for v in ("start", "width", "d", "high"))
        terms = side["terms"]
        if not (0 <= s < c and 0 <= width <= c-s and width < 63 and 0 < d < 1<<60
                and d & 1 and n-b <= high <= c and all(0 <= h < n for h, _ in terms)):
            raise ValueError("raw band, denominator or identity cutoff")
        if width and (d*J-sum(t << h for h, t in terms)) % (1 << (c-s)):
            raise ValueError("incorrect multiplier representation")
        zmax = mask(width)//d
        pieces = components(s, terms, zmax, c)
        if any(pos < high < pos+length for pos, length, _ in pieces):
            raise ValueError("split the coefficient at the identity cutoff")
        pre = band(c, k)
        retained = 0
        for pos, length, digit in pieces:
            pre |= band(pos, length)
            if pos >= high:
                retained += digit << pos
        local = {}
        breaks={v for pivot,_,dest in relations for v in [pivot,*(key for key,_ in dest)]
                if isinstance(v,int)}
        for pos, length in runs(closure(pre,b) & mask(high)):
            edges=[pos,*sorted(v for v in breaks if pos<v<pos+length),pos+length]
            for left,right in zip(edges,edges[1:]):
                local[left]=(I<<left,0,mask(right-left))
        if retained:
            local["retained"]=(I*retained,0,zmax)
        error = [0,0]
        for pivot, q, destinations in relations:
            coef, lo, hi = local.pop(pivot)
            if q<=0:raise ValueError("positive divisor required")
            first,last=lo//q,hi//q
            rem=(lo%q,hi%q) if first==last else (0,q-1)
            local[f"remainder{pivot}"]=(coef,*rem)
            err=q*coef
            for key,scale in destinations:
                dest,lower,upper=local[key]
                err-=scale*dest
                offsets=(scale*first,scale*last)
                local[key]=(dest,lower+min(offsets),upper+max(offsets))
            residual=center(err,1<<c)
            shifts=(residual*first,residual*last)
            error[0]+=min(shifts)
            error[1]+=max(shifts)
        bounds={}
        for coef, lo, hi in local.values():
            coef=center(coef,1<<c)
            if coef<0:coef,lo,hi=-coef,-hi,-lo
            if coef and (lo or hi):
                old=bounds.get(coef,(0,0))
                bounds[coef]=(old[0]+lo,old[1]+hi)
        ranges.append(bounds)
        errors.append(error)
        sides.append((s,width,d,high,pieces))
    def radius(left,right):
        return max(right[1]-left[0],left[1]-right[0])
    noise+=radius(*errors)
    rays=tuple((v,radius(ranges[0].get(v,(0,0)),ranges[1].get(v,(0,0))))
               for v in sorted(ranges[0].keys() | ranges[1].keys()))
    return c, noise, rays, sides


def divided_limbs(spec):
    n,k=spec["n"],spec["top"]
    a,b=(30*n+32)//64,(27*n+32)//64
    cap,d,A,C=n-k,spec["d"],spec["A"],spec["C"]
    I,J=pow(spec["K1"],-1,1<<n),pow(spec["K2"],-1,1<<n)
    enc,rays=[],Counter()
    if not (0<d<1<<60 and d&A&1 and max(abs(A),abs(C))<1<<60):
        raise ValueError("invalid divided digits")
    for side in spec["sides"]:
        (s,w),(high,v)=side["bands"]
        if not (high==s+b and n-b<=high<cap and 0<w<=b and 0<v<=cap-high
                and cap-s<=2*b and not (d*J-A-(C<<b)) % (1<<(cap-s))):
            raise ValueError("incorrect shortened-limb chart")
        z0,z1=mask(w)//d,mask(v)//d
        carry=(abs(A)*z0+mask(b))>>b
        spread=max(abs(A)*z0,abs(C)*z0+abs(A)*z1+carry)
        L=min(b,max(0,(max(1,spread)-1).bit_length()))
        pre=band(cap,k)|band(s,L)|band(high,min(L,cap-high))
        for pos, length in runs(closure(pre,b)&mask(high)):
            rays[abs(center(I<<pos,1<<cap))]+=mask(length)
        for coef,rad in ((C,z0),(A,z1),(1,carry)):
            rays[abs(center(I*coef<<high,1<<cap))]+=rad
        enc.extend(([s,w,d,high,-1],[v,L,A,C]))
    return cap,2*mask(n-a),tuple(sorted((q,r) for q,r in rays.items() if q and r)),enc


def run(spec, family, target, salt=1, span=None, rows=()):
    n=spec["n"]
    if spec.get("kind")=="divided-limbs":
        c,noise,rays,enc=divided_limbs(spec)
    elif spec.get("kind")=="joint-cover":
        legacy=bridge.compile_chart(dict(spec,kind="limbs"))
        c,noise,rays=legacy.cap,legacy.noise,tuple(legacy.rays)
        enc=[]
        for side in legacy.sides:
            _,_,s,w,L,high,v,_=side
            enc.extend(([s,w,1,high,-1],[v,L,spec["A"],spec["C"]]))
    else:
        c,noise,rays,sides=compile_sparse(spec)
        enc=[]
        for s,w,d,H,pieces in sides:
            enc.append([s,w,d,H,len(pieces)])
            enc.extend(pieces)
    axes=grid(c,noise,rays)
    lines=[[n,c,n if span is None else span,spec["K1"],spec["K2"],spec["G"],salt,family,target,spec.get("cover",0)]]
    lines.extend(enc)
    lines += [[len(axes)],*axes,*rows]
    return subprocess.check_output([HERE / ".sparse"],text=True,
                                  input="".join(" ".join(map(str,l))+"\n" for l in lines))


def smooth_factors(b,m,degree,k):
    if m<2 or m&(m-1) or not 1<=degree<m:
        raise ValueError("dyadic factor degree")
    base=1<<((b+m-1)//m)
    if not 0<k<base or not k&1:raise ValueError("odd factor parameter")
    z,r=base-k,1
    left=degree-1
    for j in range(m.bit_length()-1):
        power=1<<j
        factor=base**power+k**power
        if left&power:z*=factor
        else:r*=factor
    assert z*r==base**m-k**m and base**m%(1<<b)==0
    return z,r


def discover_first(I,b,limit,err):
    B=1<<b
    for q in range(1,limit+1,2):
        for h in range(-q,q+1):
            if abs(center(I*(q-B*h),B*B)) <= err:
                return q,h
    raise ValueError("no first relation in the supplied box")


if __name__=="__main__":
    req=json.loads(Path(sys.argv[1]).read_text())
    chart, rows=req["chart"],req["rows"]
    if len(rows)!=chart["n"] or any(len(row)!=2 for row in rows):
        raise ValueError("one pair of binary masks per target bit")
    if chart.get("kind") in ("limbs","scalar"):
        print(bridge.compile_chart(chart).run("input",req["target"],rows=rows),end="")
    else:
        print(run(chart,"input",req["target"],rows=rows),end="")
