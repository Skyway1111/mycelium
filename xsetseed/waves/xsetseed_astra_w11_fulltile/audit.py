"""Generate invertible-half native charts and small singular/regular full fibers."""
import argparse
import json
from pathlib import Path
from random import Random
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent / "xsetseed_astra_w10_disjoint"))
from investigate import K1, K2, STRIDE, denominator, geometry, unshift, rank


def span(gens):
    vals = [0]
    for vec in gens:
        vals += [v ^ vec for v in vals]
    return vals


def chart(n, k, family, planted):
    order = 1 << n
    size = 1 << k
    low = n-k
    unit = pow(K1, -1, order) if family == "production" else denominator(n)[3]
    inv2 = pow(K2, -1, order)
    rng = Random(10391 + k)
    axes = [(rng.getrandbits(n-2*k) << k) | (1 << i) for i in range(k)]
    bases = [rng.getrandbits(n) for _ in range(2)]
    owns = [axes.copy(), axes.copy()]
    sends = [[1 << i for i in range(k)] for _ in range(2)]
    if planted:
        for s in range(2):
            owns[s] = [v ^ (rng.getrandbits(k) << low) for v in owns[s]]
            for _ in range(4*k):
                j, l = rng.sample(range(k), 2)
                sends[s][j] ^= sends[s][l]
    own = list(map(span, owns))
    send = list(map(span, sends))
    if planted:
        a, b = (30*n+32)//64, (27*n+32)//64
        def mix(u):
            u %= order
            y = ((u ^ (u >> a)) * pow(unit, -1, order)) % order
            return ((y ^ (y >> b)) * K2) % order
        seed = rng.randrange(order)
        words = [mix(seed), mix(seed+STRIDE)]
        ids = [rng.randrange(size), rng.randrange(size)]
        bases = [words[s] ^ own[s][ids[s]] ^ (send[1-s][ids[1-s]] << low) for s in range(2)]
    sides = [[(base ^ v, tag) for v, tag in zip(vs, tags)]
             for base, vs, tags in zip(bases, own, send)]
    return unit, inv2, STRIDE % order, sides


def fields(n, k, I, J, G, sides):
    size, modulus = 1 << k, 1 << (n-k)
    b = (27*n+32)//64
    h = min(k, n-2*b)
    u, v = n-k-b, max(0,n-k-2*b)
    clear = (modulus-1) & ~((size-1) << u) & ~(((1 << h)-1) << v)
    dual, primal, widths, ell = geometry(n,k,I)
    K = pow(I, -1, 1 << n)
    decoded, metadata = [], []
    for side, entries in enumerate(sides):
        labels, clears, masks = [], [], []
        for raw, _ in entries:
            y = unshift(raw*J % modulus,b)
            C, a, bb = y & clear, (y >> u) % size, (y >> v) % (1 << h)
            phase = I*C-side*G
            z = phase % modulus
            coeff = [row[0]*z//modulus for row in dual]
            p0, p1, p2 = [x-sum(a*b for a,b in zip(row,coeff))
                          for x,row in zip((z,0,0),primal)]
            q, rem = divmod(K*(p0-phase)+(p1 << u)+(p2 << v),modulus)
            assert rem == 0
            labels.append((q % size, p1, p2, a, bb, p0))
            clears.append(C); masks.append(a | (bb << k))
        from collections import Counter
        cs, ms = Counter(clears), Counter(masks)
        decoded.append(labels)
        metadata.append(dict(cleared_rank=rank(x ^ clears[0] for x in clears),
                             mask_rank=rank(x ^ masks[0] for x in masks),
                             unique_both=sum(cs[x]==ms[y]==1 for x,y in zip(clears,masks))))
    return decoded, metadata, widths[0], str(ell)


def run(binary, args, data):
    inp = " ".join(map(str, data))
    proc = subprocess.run([str(HERE / binary), *args], input=inp, text=True, capture_output=True)
    if proc.returncode:
        raise RuntimeError((binary, proc.stderr, proc.stdout[:1000]))
    return [json.loads(line) for line in proc.stdout.splitlines()]


def det(n, k, f, family, planted=False):
    r = k-f
    I,J,G,sides = chart(n,k,family,planted)
    dual,_,w,_ = geometry(n,r,I)
    mod = 1 << (n-r)
    axes = [(row[0] % mod,min(mod//2,sum(abs(v)*s for v,s in zip(row,w)))) for row in dual]
    if family=="denominator":
        q = denominator(n)[0]
        b = (27*n+32)//64
        d = [q, *(min(t,mod-t) for j in (1,2) for t in [q*I*(1 << max(0,n-r-j*b)) % mod])]
        axes.append((q,min(mod//2,sum(x*y for x,y in zip(d,w)))))
    data = [n,k,f,I,J,G,len(axes),*(v for t in axes for v in t)]
    if n==64:
        for side in sides:
            data.extend([len(side),*(v for t in side for v in t)])
    row, = run(".tiles", ["native" if n==64 else "small"], data)
    if planted: assert row["seeds"]>=1
    print(json.dumps(dict(family=family, planted_tile=planted, **row)),flush=True)


def prefixes(n,k,family):
    I,J,G,sides = chart(n,k,family,False)
    labels, meta, noise, ell = fields(n,k,I,J,G,sides)
    rng = Random(89723+k)
    if k==15:
        labels = [rng.sample(side,384) for side in labels]
    depths = sorted({1, max(1,(2*k)//5), k//2, k})
    data = [k,max(0,k-n+2*((27*n+32)//64)),noise,len(depths),*depths]
    for side in labels:
        data.extend([len(side),*(v for row in side for v in row)])
    for row in run(".prefixes",[],data):
        print(json.dumps(dict(n=n,k=k,family=family,ell=ell,labels=meta,**row)),flush=True)


def existential(n,k,family):
    from itertools import product
    I,J,G,sides = chart(n,k,family,False)
    if n==64 and k==15:
        rng=Random(70109)
        sides=[rng.sample(side,16) for side in sides]
    decoded,_,W,_=fields(n,k,I,J,G,sides)
    dual,primal,widths,_=geometry(n,k,I)
    m=1<<(n-k); b=(27*n+32)//64; h=min(k,n-2*b); f=max(1,k//4)
    bounds=[(sum(abs(v)*w for v,w in zip(row,widths))+m-1)//m for row in dual]
    limits=[(min(l[i] for l in decoded[0])-max(r[i] for r in decoded[1])-w,
             max(l[i] for l in decoded[0])-min(r[i] for r in decoded[1])+w)
            for i,w in zip((5,1,2),widths)]
    shifts=[]
    for z in product(*(range(-v,v+1) for v in bounds)):
        vec=[sum(a*b for a,b in zip(row,z)) for row in primal]
        if any(not lo<=v<=hi for v,(lo,hi) in zip(vec,limits)):
            continue
        p0,x,y=vec
        q,rem=divmod(pow(I,-1,1<<n)*p0+(x<<(n-k-b))+(y<<max(0,n-k-2*b)),m)
        assert not rem
        shifts.append((q%(1<<k),x,y,p0))
    data=[n,k,k-h,f,I,J,G,W,len(shifts),*(v for z in shifts for v in z)]
    for side,source in zip(decoded,sides):
        data.append(len(side))
        for label,(word,_) in zip(side,source):
            data.extend((*label,word))
    row,=run(".existential",[],data)
    print(json.dumps(dict(n=n,k=k,f=f,family=family,**row)),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["gate","small","native","prefixes","existential"])
    opt=p.parse_args().mode
    if opt=="gate":
        det(12,2,1,"production"); det(13,2,1,"denominator")
        prefixes(16,3,"production")
        existential(12,2,"production"); existential(18,3,"denominator")
    elif opt=="small":
        for n in range(12,25):
            for family in ("production","denominator"):
                det(n,max(2,(10*n+32)//64),1,family)
    elif opt=="existential":
        for n in [*range(12,25),64]:
            for family in ("production","denominator"):
                for k in ((9,10,11,15) if n==64 else [max(2,(10*n+32)//64)]):
                    existential(n,k,family)
    elif opt=="prefixes":
        for family in ("production","denominator"):
            for k in (9,10,11,15):
                prefixes(64,k,family)
    else:
        for family in ("production","denominator"):
            for k in (9,10,11,15):
                det(64,k,k-7,family)
                det(64,k,k-8,family)
                det(64,k,k-8,family,True)
