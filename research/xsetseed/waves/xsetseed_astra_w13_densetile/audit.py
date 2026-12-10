"""Compile dense.cpp first. All input generation is deterministic."""
import argparse
import json
import math
import subprocess
from pathlib import Path
from random import Random

HERE = Path(__file__).resolve().parent
K1 = 0xBF58476D1CE4E5B9
K2 = 0x94D049BB133111EB
STRIDE = 0x9E3779B97F4A7C15
DENOM = 9237383229939034859
HARD = pow(31489458901606399, -1, 1 << 64)


def mask(n):
    return (1 << n) - 1


def pivots(xs):
    piv = {}
    for x in xs:
        while x and x.bit_length() in piv:
            x ^= piv[x.bit_length()]
        if x:
            piv[x.bit_length()] = x
    return piv


def basis(rng, w, d):
    out = []
    while len(out) < d:
        x = rng.getrandbits(w)
        if len(pivots(out + [x])) > len(out):
            out.append(x)
    return out


def kernel(rows, w):
    piv = pivots(rows)
    free = []
    for j in range(w):
        if j + 1 in piv:
            continue
        x = 1 << j
        for h in sorted(piv):
            if (x & piv[h]).bit_count() & 1:
                x |= 1 << (h - 1)
        free.append(x)
    return free


def lin(cols, x):
    return sum_mod2(c for i, c in enumerate(cols) if (x >> i) & 1)


def sum_mod2(xs):
    u = 0
    for v in xs:
        u ^= v
    return u


def split(n, x):
    return (x & mask(n), x >> n)


def matrix(n, family, rng, pL=0, pH=0, r=0):
    if family == "supported":
        exterior = [j for j in range(2*n) if j % n >= (pL if j < n else pH)]
        interior = [j for j in range(2*n) if j not in exterior]
        def scatter(x, indices):
            return sum(((x >> i) & 1) << j for i, j in enumerate(indices))
        raw = [scatter(z, interior) for z in basis(rng, len(interior), r)]
        raw.extend(scatter(z, exterior) ^ scatter(rng.getrandbits(len(interior)), interior)
                   for z in basis(rng, len(exterior), n-r))
        return [lin(raw, v) for v in basis(rng, n, n)]
    left = basis(rng, n, n)
    if family == "aligned":
        lower=basis(rng,pL,pL)
        upper=basis(rng,n-pL,n-pL)
        bcols=[z ^ (rng.getrandbits(n-pL)<<pL) for z in lower]+[z<<pL for z in upper]
        columns=left+[lin(left,z) for z in bcols]
        return [sum(((c>>i)&1)<<j for j,c in enumerate(columns)) for i in range(n)]
    if family == "swap":
        e = max(1, (n+4)//8)
        perm = list(range(e, 2*e)) + list(range(e)) + list(reversed(range(2*e, n)))
    elif family == "lag":
        h = n//2
        lag = max(1, (5*n+32)//64)
        perm = list(reversed(range(n-h))) + [n-h+(i+lag) % h for i in range(h)]
    else:
        raise ValueError(family)
    columns = left + [left[j] for j in perm]
    return [sum(((c >> i) & 1) << j for j, c in enumerate(columns)) for i in range(n)]


def rows_rank(n, rows, pL, pH):
    end = mask(pL) | (mask(pH) << n)
    return n-len(pivots(row & ~end for row in rows))


def high_rank(n, rows, dL, dH):
    hi = (mask(dL) << (n-dL)) | (mask(dH) << (2*n-dH))
    return len(pivots(row & hi for row in rows))


def mix(n, k1, k2, u):
    a, b = (30*n+32)//64, (27*n+32)//64
    u &= mask(n)
    y = k1*(u ^ (u >> a)) & mask(n)
    return k2*(y ^ (y >> b)) & mask(n)


def syndrome(n, rows, l, h):
    word = l | (h << n)
    return sum(((x & word).bit_count() & 1) << i for i, x in enumerate(rows))


def invoke(mode, n, k1, k2, g, target, rows, tail, stream=False):
    data = [n, k1, k2, g, target]
    for row in rows:
        data.extend(split(n, row))
    data.extend(tail)
    proc = subprocess.run([str(HERE/".dense"), mode] + ([] if stream else ["audit"]),
                          input=" ".join(map(str, data)), text=True, capture_output=True, check=True)
    return list(map(int, proc.stdout.split())) if stream else json.loads(proc.stdout)


def parameters(n, serial):
    k1 = (K1, DENOM, HARD)[serial % 3] & mask(n)
    g = (STRIDE, 0, 1 << (n-1), mask(n), STRIDE ^ 0x4059)[serial % 5] & mask(n)
    k2 = (K2 if serial % 3 != 2 else 0xD7235FC54A16B923) & mask(n)
    return k1, k2, g


def forward_case(n, variant, native=False, extreme=False):
    rng = Random(130010 + 31*n + variant)
    p = max(2, (15*n+32)//64)
    pL, pH, cut = (p, p, p) if not variant else (p-1, p+1, p-1)
    rows = matrix(n, "swap" if not variant else "supported", rng, pL, pH, p)
    k1,k2,g = parameters(n, (n+variant) if not native else (3 if not variant else 5))
    if native:
        g = STRIDE if not variant else mask(n)
        k1 = K1 if not variant else DENOM
    if extreme:
        g=STRIDE & mask(n)
        pL=pH=cut=p
        rows=matrix(n,"aligned" if variant else "supported",rng,p,p,2*p)
        assert rows_rank(n,rows,p,p)==(p if variant else 2*p)
    a = (30*n+32)//64
    if native:
        own = [j for j in range(n) if j % a < cut]
        other = sorted(set(range(n)) - set(own))
        bits = rng.sample(own, 4) + rng.sample(other, 16)
        vary = sum(1 << j for j in bits)
    else:
        vary = mask(n)
    fixed = rng.getrandbits(n) & ~vary
    u = (rng.getrandbits(n) & vary) | fixed
    plant = native or (n+variant) % 4 != 0
    t = (syndrome(n, rows, mix(n,k1,k2,u), mix(n,k1,k2,u+g)) if plant else rng.getrandbits(n))
    tail = [pL,pH,cut,vary,fixed]
    out = invoke("forward",n,k1,k2,g,t,rows,tail)
    assert out["rank"] == rows_rank(n,rows,pL,pH)
    assert out["oracle"] == 1 << vary.bit_count() and (not plant or out["seeds"] >= 1)
    if n <= 14:
        seen = invoke("forward",n,k1,k2,g,t,rows,tail,stream=True)
        want = [u for u in range(1 << n) if syndrome(n,rows,mix(n,k1,k2,u),mix(n,k1,k2,u+g)) == t]
        assert sorted(seen) == want
    return dict(method="forward",n=n,variant=variant,extreme=extreme,cut=cut,pL=pL,pH=pH,planted=plant,**out)


def high_case(n, variant, native=False, edge=None, optimal=False, unrestricted=False):
    rng = Random(133610 + 109*n + variant)
    b = (27*n+32)//64
    h = n-2*b
    left_width=max(1,round(n*44/(64*math.log2(36)))) if optimal else h
    dL, dH = left_width, min(b,left_width+max(1,(5*n+32)//64))
    if variant % 2:
        dL,dH = dH,dL
    rows = matrix(n,"lag",rng)
    if variant % 2:
        rows = [((z&mask(n)) << n) | (z >> n) for z in rows]
    if unrestricted:
        requested=min(dL+dH,max(dL,dH)+1)
        rows=matrix(n,"supported",rng,n-dL,n-dH,n-requested)
        assert high_rank(n,rows,dL,dH)==requested
    k1,k2,g = parameters(n, n+variant if not native else variant)
    if native:
        k1 = (K1,DENOM,HARD)[variant % 3]
        g = STRIDE
    width = max(dL,dH)
    # Compile every single-branch position and some two-branch positions.
    both = min(dL,dH)
    v = min(both, 3 if n<64 else 5)
    start = width-both
    compiled = mask(start) | (mask(v) << start)
    if variant % 2:
        compiled = mask(start) | (mask(v) << (width-v))
    if optimal:
        compiled = mask(width)
    u = rng.getrandbits(n)
    left,right = mix(n,k1,k2,u),mix(n,k1,k2,u+g)
    if edge is not None:
        W = 2*mask(n-(30*n+32)//64)
        e = {"+W": W, "-W": -W, "+W+1": W+1, "-W-1": -W-1}[edge]
        def output(v):
            y=k1*v & mask(n)
            return k2*(y ^ (y >> b)) & mask(n)
        v0 = rng.getrandbits(n)
        left,right = output(v0),output(v0+g+e)
    plant = native or (n+variant) % 5 != 0
    t = syndrome(n,rows,left,right) if plant else rng.getrandbits(n)
    tail = [dL,dH,compiled,int(native),left,right]
    out = invoke("high",n,k1,k2,g,t,rows,tail)
    assert out["rank"] == high_rank(n,rows,dL,dH)
    if native:
        assert out["oracle_raw"] == 1 << (dL+dH) and out["oracle"] == 1 << (dL+dH-out["rank"])
        if edge in ("+W","-W"):
            assert out["graph"] >= 1
    else:
        assert out["bases"] == 1 << (n-dL-dH+out["rank"]) and out["oracle"] == 1 << n
    if plant and edge is None:
        assert out["seeds"] >= 1
    if n <= 14:
        seen = invoke("high",n,k1,k2,g,t,rows,tail,stream=True)
        want = [u for u in range(1<<n) if syndrome(n,rows,mix(n,k1,k2,u),mix(n,k1,k2,u+g)) == t]
        assert sorted(seen) == want
    return dict(method="high",n=n,variant=variant,dL=dL,dH=dH,edge=edge,optimal=optimal,unrestricted=unrestricted,planted=plant and edge is None,**out)


def tile_case(n,k,variant,origin_type,aligned=False):
    rng = Random(131777 + n*375 + k*80 + variant)
    tries=0
    while True:
        tries += 1
        rows = basis(rng,2*n,n)
        axes = [kernel(rows + [1 << (off+j) for j in range(n-k)],2*n) for off in (n,0)]
        if any(len(side)!=k for side in axes):
            continue
        if len(pivots(axes[0]+axes[1])) != 2*k:
            continue
        if any(len(pivots((v >> (s*n)) & mask(n-k) for v in xs))!=k for s,xs in enumerate(axes)):
            continue
        if any(len(pivots((v >> ((1-s)*n+n-k)) & mask(k) for v in xs))!=k for s,xs in enumerate(axes)):
            continue
        break
    k1,k2,g = parameters(n,variant)
    if n==64:
        g = STRIDE
    if aligned:
        k1=(1 << (n-1)) | 1
        k2=k1 if variant % 2 else 1
        g=(1 << (n-1)) | (rng.getrandbits(n-(30*n+32)//64+1)) | 1
    u = rng.getrandbits(n); pos = [rng.randrange(1<<k),rng.randrange(1<<k)]
    phys = mix(n,k1,k2,u) | (mix(n,k1,k2,u+g) << n)
    origin = phys ^ lin(axes[0],pos[0]) ^ lin(axes[1],pos[1])
    if origin_type == "uniform":
        origin = rng.getrandbits(2*n)
    l,h = split(n,origin)
    tail = [k, int(n<64),l,h] if aligned else [k,l,h]
    for side in axes:
        for v in side:
            tail.extend(split(n,v))
    out=invoke("aligned" if aligned else "tile",n,k1,k2,g,syndrome(n,rows,l,h),rows,tail)
    if origin_type=="planted":
        assert out["seeds"] >= 1 and out["interval"] >= out["seeds"]
        if not aligned and out["interval"] == 1:
            assert out["last_hit"] == (pos[0] << k) + pos[1]
    if aligned and n<64:
        assert out["oracle"]==out["pairs"]==1<<n
        if n<=14:
            target=syndrome(n,rows,l,h)
            stream=invoke("aligned",n,k1,k2,g,target,rows,tail,stream=True)
            want=[u for u in range(1<<n) if syndrome(n,rows,mix(n,k1,k2,u),mix(n,k1,k2,u+g))==target]
            assert sorted(stream)==want
    return dict(method="aligned" if aligned else "tile",n=n,k=k,variant=variant,origin=origin_type,tries=tries,
                R=high_rank(n,rows,2*k,2*k),**out)


def bounds():
    u,g,b=map(math.log2,(15/4,36,10))
    lag=5
    v=(54+10*u-2*lag)/(u+g)
    d=(64+lag+10*b-10*g)/(1+b)
    c=(54-2*lag)/g
    return dict(optimal_high=dict(dL=c,dH=c+lag,full=64-c,raw=34+c+lag),high_example=dict(v=v,build=2*lag+v*g,query=54+(10-v)*u,raw=34+15,
                                  symmetric_cut=d,symmetric_input=64+lag-d),
                low_example=dict(p=15,owned=34,r=14,query=34+30-14,visits=64-14),
                asym_lll=[dict(k=k,r=15-k,exponent=3-15/k,break_even=2-7.5/k) for k in (10,11,11.37)])


def plot():
    from tempfile import TemporaryDirectory
    import os
    with TemporaryDirectory(dir=HERE) as cache:
        os.environ["MPLCONFIGDIR"]=cache
        import matplotlib
        matplotlib.use("Agg")
        matplotlib.rcParams["svg.hashsalt"]="wave13a"
        matplotlib.rcParams["svg.fonttype"]="none"
        import matplotlib.pyplot as plt
        def best(dL,dH,c):
            two=min(dL,dH)
            end=max(dL,dH)
            counts=[max(0,two-10), max(0,end-max(10,two)), min(10,two), max(0,min(10,end)-two)]
            build=[math.log2(v) for v in (10,4,36,8)]
            query=[math.log2(v) for v in (7/2,2,15/4,2)]
            cold=0
            probes=64-c+sum(z*w for z,w in zip(counts,query))
            for i,count in enumerate(counts):
                take=min(count,max(0,(probes-cold)/(build[i]+query[i])))
                probes-=take*query[i]
                cold+=take*build[i]
            return max(cold,probes)
        xs=[5.5+i*.025 for i in range(341)]
        fig,ax=plt.subplots(figsize=(7,3.65),layout="constrained")
        for label,color,ds in [("Symmetric high cuts","#80503b",lambda c:(c+5,c+5)),
                               ("Asymmetric high cuts","#145c80",lambda c:(c,c+5))]:
            ax.plot(xs,[best(*ds(x),x) for x in xs],color=color,lw=2.2,label=label)
        info=bounds()
        d=info["high_example"]["symmetric_cut"]-5
        c=info["optimal_high"]["dL"]
        for x,y,dy,col in [(d,best(d+5,d+5,d),6,"#80503b"),(c,best(c,c+5,c),-15,"#145c80")]:
            ax.scatter([x],[y],s=24,color=col,zorder=4)
            ax.annotate(f"{y:.3f}",(x,y),xytext=(3,dy),textcoords="offset points",color=col)
        ax.axhline(56.5,color="#50575a",ls="--",lw=1.1,label="Universal frontier")
        ax.set(xlabel="Nullity of deleted columns (units of n/64)",ylabel="Build and query exponent (units of n/64)")
        ax.set_ylim(54.9,59.2)
        ax.spines[["top","right"]].set_visible(False)
        ax.legend(frameon=False,loc="lower left",fontsize=9)
        ax.grid(axis="y",alpha=.17)
        fig.savefig(HERE/"high-cuts.svg",metadata={"Date":None})
        plt.close(fig)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("mode",choices=["gate","small","native","aligned","optimal","extra","bounds","figure"])
    mode=ap.parse_args().mode
    def write(x):
        print(json.dumps(x,sort_keys=True),flush=True)
    if mode=="figure":
        plot(); return
    if mode=="bounds":
        write(bounds()); return
    if mode=="extra":
        for n in [*range(12,25),64]:
            for v in ([0,1] if n==64 else [n%2]):
                write(forward_case(n,v,n==64,True))
                write(high_case(n,v,n==64,unrestricted=True))
        return
    if mode=="optimal":
        for n in [*range(12,25),64]:
            for variant in ([0,1] if n==64 else [n%2]):
                write(high_case(n,variant,n==64,optimal=True))
        return
    if mode=="aligned":
        for n in [*range(12,25),64]:
            for k in ([10,11] if n==64 else [max(1,(10*n+32)//64)]):
                for variant in (range(2) if n==64 else [n%2]):
                    for origin in (("planted","uniform") if n==64 else [("planted","uniform")[n%2]]):
                        write(tile_case(n,k,variant,origin,True))
        return
    for n in ([12] if mode=="gate" else range(12,25) if mode=="small" else [64]):
        for variant in range(2):
            write(forward_case(n,variant,n==64))
            write(high_case(n,variant,n==64))
        if n==64:
            for i,edge in enumerate(("+W","-W","+W+1","-W-1")):
                write(high_case(n,2+i,True,edge))
        for k in ([10,11] if n==64 else [max(1,(10*n+32)//64)]):
            for variant in range(3 if n==64 else 1):
                for origin in ("planted","uniform"):
                    write(tile_case(n,k,variant,origin))


if __name__=="__main__":
    main()
