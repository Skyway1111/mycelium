"""Reproducible physical charts, exact dual axes, and campaign runs."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
from random import Random
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent / "xsetseed_astra_w10_disjoint"))
from investigate import K1, K2, STRIDE, denominator
from lattice import lll


def pivots(values):
    rows = {}
    for x in values:
        while x and x.bit_length() - 1 in rows:
            x ^= rows[x.bit_length() - 1]
        if x:
            rows[x.bit_length() - 1] = x
    return rows


def kernel(rows, width):
    basis = pivots(rows)
    free = []
    for j in range(width):
        if j in basis:
            continue
        x = 1 << j
        for i, row in sorted(basis.items()):
            if (x & row).bit_count() & 1:
                x |= 1 << i
        free.append(x)
    return free


def random_basis(rng, width, dim):
    out = []
    while len(out) < dim:
        x = rng.getrandbits(width)
        if len(pivots(out + [x])) > len(out):
            out.append(x)
    return out


def lin(cols, x):
    z = 0
    for i, col in enumerate(cols):
        if (x >> i) & 1:
            z ^= col
    return z


def graph(n, k, kind, rng):
    low, mask = n-k, (1 << n)-1
    if kind in ("adjacent", "carry"):
        outer = n-2*k
        l = random_basis(rng, k, k)
        h = random_basis(rng, k, k)
        top = lambda: (0 if kind == "carry" else rng.getrandbits(k)) << low
        p = [(1 << (outer+i)) ^ top() ^ (l[i] << (low+n)) for i in range(k)]
        q = [((1 << (outer+i)) ^ top()) << n ^ (h[i] << low) for i in range(k)]
        mid = random_basis(rng, outer, outer)
        z = [(1 << i) ^ (rng.getrandbits(2*k) << outer)
             ^ ((mid[i] ^ (rng.getrandbits(2*k) << outer)) << n) for i in range(outer)]
        basis = p+q+z
        return kernel(basis, 2*n), p, q, z, 1
    for attempt in range(1, 10000):
        rows = random_basis(rng, 2*n, n)
        basis = kernel(rows, 2*n)
        # Coefficients of kernel vectors that kill the opposite low coordinates.
        side = []
        for offset in (n, 0):
            constraints = [sum(((g >> (offset+i)) & 1) << j for j, g in enumerate(basis))
                           for i in range(low)]
            side.append([lin(basis, v) for v in kernel(constraints, n)])
        p, q = side
        if len(p) != k or len(q) != k or len(pivots(p+q)) != 2*k:
            continue
        z = []
        for v in basis:
            if len(pivots(p+q+z+[v])) > 2*k+len(z):
                z.append(v)
        assert len(z) == n-2*k and all(((v >> n) & ((1 << low)-1)) == 0 for v in p)
        assert all((v & ((1 << low)-1)) == 0 for v in q)
        return rows, p, q, z, attempt
    raise AssertionError("transverse chart")


@lru_cache(None)
def axes(n, r, I):
    P, a, b = 1 << n, (30*n+32)//64, (27*n+32)//64
    W = 2*((1 << (n-a))-1)
    def basis(full):
        modulus = P if full else P >> r
        bands = list(range(0 if full else 1, 3))
        locations = [max(0, n-r-j*b) for j in bands]
        coeff = [(I << s) % modulus for s in locations]
        weights = [W]+[(1 << (n-j*b-s))-1 for j, s in zip(bands, locations)]
        rows = [[1, *coeff]] + [[0, *[modulus*int(i == j) for j in range(len(bands))]]
                                for i in range(len(bands))]
        out = []
        for v in lll([[x*y for x, y in zip(row, weights)] for row in rows]):
            mul = v[0]//W
            if not full:
                mul <<= r
            if mul:
                out.append(abs(mul))
        return out
    def norm(x):
        x %= P
        return min(x, P-x)
    def config(q):
        spread = 0
        for i in range(n-r, n):
            u = 1 << i
            spread += max(norm(q*I*(u + sign*(u >> b) + other*(u >> (2*b))))
                          for sign in (-1, 1) for other in (-1, 1))
        noise = norm(q)*W
        # Sixteen subdivisions across the digit span, at most a bin of noise.
        width = max(1, noise, (spread+15)//16)
        shift = (width-1).bit_length()
        return (q, shift, noise) if shift < n else None
    original = [x for q in basis(False) if (x := config(q)) is not None]
    extra = [x for q in basis(True) if q % (1 << r) and (x := config(q)) is not None]
    if extra:
        original.append(min(extra, key=lambda x: (x[1], x[2])))
    return list(dict.fromkeys(original))


@lru_cache(None)
def first_inverse(n,family):
    if family=="production":
        return pow(K1,-1,1<<n)
    if family=="denominator":
        return denominator(n)[3]
    source=HERE.parent/"xsetseed_astra_w5_omegak"/"growing.jsonl"
    for row in map(json.loads,source.read_text().splitlines()):
        if row["n"]==n:
            return pow(row["K1"],-1,1<<n)
    raise ValueError("no published Wave 5A instance at this width")


def instance(n, k, kind, family, planted, trial, whole, boundary=None, table_bits=None):
    I = first_inverse(n,family)
    J = pow(K2, -1, 1 << n)
    mask, a, b = (1 << n)-1, (30*n+32)//64, (27*n+32)//64
    G = STRIDE & mask
    if kind=="carry":
        J = (J & ~((1 << (2*k))-1)) | pow(3, -1, 1 << (2*k))
    rng = Random(120071 + 1103*n+37*k+100003*trial)
    rows, p, q, z, attempts = graph(n, k, kind, rng)
    base = rng.getrandbits(2*n)
    if planted:
        def mix(u):
            u &= mask
            y = ((u ^ (u >> a)) * pow(I, -1, 1 << n)) & mask
            return ((y ^ (y >> b))*pow(J,-1,1 << n)) & mask
        seed, pi, qi = rng.getrandbits(n), rng.randrange(1 << k), rng.randrange(1 << k)
        base = mix(seed) ^ (mix(seed+G) << n) ^ lin(p, pi) ^ lin(q, qi)
        if whole:
            base ^= lin(z, rng.getrandbits(n-2*k))
    if boundary is not None:
        assert not planted
        pi, qi = rng.randrange(1 << k), rng.randrange(1 << k)
        x = base ^ lin(p,pi) ^ lin(q,qi)
        def phase(raw):
            w = J*raw & mask
            return (I*(w^(w>>b)^(w>>(2*b)))) & mask
        diff = phase(x>>n)-phase(x&mask)
        W = 2*((1 << (n-a))-1)
        if boundary in ("zero", "half"):
            G = 0 if boundary=="zero" else 1 << (n-1)
        else:
            sign = -1 if boundary.startswith("-") else 1
            G = (diff-sign*(W+int(boundary.endswith("1")))) & mask
    r = min(k, max(1, (a-2*k+1)//2))
    geo = axes(n, r, I) if kind == "dense" else []
    t = k if table_bits is None else table_bits
    vals = [n, k, r, I, J, G, int(whole), {"dense":0,"adjacent":1,"carry":2}[kind], t, len(geo)]
    for row in geo:
        vals.extend(row)
    for v in [base, *p, *q, *z, *rows]:
        vals += [v & mask, v >> n]
    out = subprocess.run([str(HERE/".joint")], input=" ".join(map(str, vals)), text=True,
                         capture_output=True, check=False)
    if out.returncode:
        raise RuntimeError((n, k, kind, family, out.stderr, out.stdout))
    row = json.loads(out.stdout)
    if planted:
        assert row["seeds"] > 0
    return dict(**({"stride_case":boundary,"G":G} if boundary else {}),
                n=n, k=k, kind=kind, family=family, planted=planted, trial=trial,
                whole=whole, table_bits=t if kind!="dense" else None, sampled_matrices=attempts, residual=r if geo else None,
                axes=[list(v) for v in geo], **row)


def rank_instance(n,k,family):
    d=2*k if n==64 else min((27*n+32)//64, max(k,n-2*((27*n+32)//64),2*k+n%3-1))
    rank_d=d+1
    rng=Random(991277+n+131*k)
    def fill(cols,width,dim):
        cols=cols[:]
        while len(cols)<dim:
            value=rng.getrandbits(width)
            if len(pivots(cols+[value]))>len(cols):
                cols.append(value)
        return cols
    while True:
        hi=[fill([1 << (i+off) for i in range(k)],rank_d,d) for off in (0,k-1)]
        if len(pivots(hi[0]+hi[1]))==rank_d:
            break
    change=random_basis(rng,n,n)
    sides=[]
    for high in hi:
        # The last k columns on each side have a one-dimensional intersection.
        cols=fill(high,n,n)
        sides.extend(lin(change,x) for x in cols[d:]+high[k:]+high[:k])
    rows=[sum(((col>>i)&1)<<j for j,col in enumerate(sides)) for i in range(n)]
    mask=(1<<n)-1
    I=first_inverse(n,family)
    J=pow(K2,-1,1<<n)
    whole=n!=64
    G=STRIDE & mask
    u=rng.getrandbits(n)
    def mix(u):
        u &= mask
        y=((u^(u>>((30*n+32)//64)))*pow(I,-1,1<<n))&mask
        return ((y^(y>>((27*n+32)//64)))*K2)&mask
    base=mix(u)|(mix(u+G)<<n)
    t=min(d,k+1) if whole else k
    data=[n,k,d,t,I,J,G,int(whole)]
    for x in [base,*rows]:
        data.extend([x&mask,x>>n])
    proc=subprocess.run([str(HERE/".joint"),"rank"],input=" ".join(map(str,data)),
                        text=True,capture_output=True)
    if proc.returncode:
        raise RuntimeError((n,k,proc.returncode,proc.stderr))
    row=json.loads(proc.stdout)
    assert row["R_d"]==rank_d and row["R_k"]==2*k-1 and row["seeds"]>=1
    if n<=16:
        target=sum(((r & base).bit_count()&1)<<i for i,r in enumerate(rows))
        words=[n,k,d,t,I,J,G,target]+data[10:]
        solved=subprocess.run([str(HERE/".joint"),"solve"],input=" ".join(map(str,words)),
                              text=True,capture_output=True,check=True)
        got=sorted(map(int,solved.stdout.split()))
        assert len(got)==row["seeds"] and len(set(got))==len(got) and u in got
        for seed in got:
            raw=mix(seed)|(mix(seed+G)<<n)
            assert all(((r&(raw^base)).bit_count()&1)==0 for r in rows)
        row["cli_seeds"]=got
    return dict(n=n,k=k,d=d,table_bits=t,family=family,whole=whole,**row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["gate", "small", "native", "case", "carry", "boundaries", "deep", "rank", "wave5"])
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--kind", choices=["dense", "adjacent", "carry"], default="dense")
    ap.add_argument("--family", choices=["production", "denominator", "wave5"], default="production")
    ap.add_argument("--table-bits",type=int)
    ap.add_argument("--trial",type=int,default=0)
    ap.add_argument("--planted", action="store_true")
    opt = ap.parse_args()
    if opt.mode=="rank":
        for n in [*range(12,25),64]:
            for k in ((10,11) if n==64 else (max(2,(10*n+32)//64),)):
                for f in ("production","denominator"):
                    print(json.dumps(rank_instance(n,k,f)),flush=True)
        return
    if opt.mode == "case":
        cases = [(opt.n,opt.k,opt.kind,opt.family,opt.planted,opt.trial,False,None,opt.table_bits)]
    elif opt.mode == "gate":
        cases = [(12,2,s,f,True,0,s=="adjacent") for s in ("dense","adjacent")
                 for f in ("production","denominator")]
    elif opt.mode == "wave5":
        cases=[(n,k,s,"wave5",bool(trial),trial,n!=64 and s=="adjacent")
               for n in (16,20,24,64) for k in ((10,11) if n==64 else (max(2,(10*n+32)//64),))
               for s in ("dense","adjacent") for trial in ((0,1) if n==64 else (0,))]
    elif opt.mode == "deep":
        cases=[(64,k,"adjacent",f,False,trial,False,None,t)
               for k,t,trial in ((10,14,0),(11,15,57)) for f in ("production","denominator")]
    elif opt.mode == "boundaries":
        cases = [(n,k,s,f,False,2,whole,edge)
                 for n,k,s,whole in [(12,2,"dense",True),(16,3,"dense",True),
                                     (24,4,"adjacent",False),(64,10,"adjacent",False),
                                     (64,11,"carry",False)]
                 for f in ("production","denominator") for edge in ("+W","-W","+W1","-W1","zero","half")]
    elif opt.mode == "carry":
        cases = [(n,k,"carry",f,True,0,n!=64) for n in [*range(12,25),64]
                 for k in ((10,11) if n==64 else (max(2,(10*n+32)//64),))
                 for f in ("production","denominator")]
    elif opt.mode == "small":
        cases = [(n,max(2,(10*n+32)//64),s,f,(n%3)==0,n%2,s=="adjacent",None,
                  max(2,(10*n+32)//64)+1 if s=="adjacent" else None)
                 for n in range(12,25) for s in ("dense","adjacent")
                 for f in ("production","denominator")]
    else:
        cases = [(64,k,s,f,bool(trial),trial,False) for k in (10,11)
                 for s in ("dense","adjacent") for f in ("production","denominator")
                 for trial in (0,1)]
    for args in cases:
        print(json.dumps(instance(*args)), flush=True)

if __name__ == "__main__":
    main()
