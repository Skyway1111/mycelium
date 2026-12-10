"""Independent forward scans, including full-width physical output sections."""
import argparse
from random import Random
from tempfile import TemporaryDirectory
import numpy as np
from fixtures import audit, extremal_family, family, identity, inverse, lin, random_gl, rows, variants
from solve import CUT_BET, HERE, Elim, compile_worker, cut_for_mask, shifts, solve
from shared import U64, domain, forward, inverse_mixer, mix, table, vinv, vmul


def reference(n,k1,k2,G,left,right,target,section):
    mask = (1 << n) - 1
    tables = table(left), table(right)
    result = []
    fixed, value = section or (0,0)
    for words in domain(value,mask ^ fixed):
        seeds = vinv(words,n,k1,k2) if section else words
        x = forward(seeds,n,k1,k2)[0]
        y = forward(seeds + U64(G),n,k1,k2)[0]
        if section:
            assert np.array_equal(x,words)
        result.extend(map(int,seeds[(vmul(x,tables[0]) ^ vmul(y,tables[1])) == U64(target)]))
    return sorted(result), 1 << (n-fixed.bit_count())


def instance(n, name, exe):
    rng = Random(0x23A000 + 199*n + sum((i+1)*ord(c) for i,c in enumerate(name)))
    sharp = name.endswith('-grid')
    family_name = name.removesuffix('-grid')
    regular_window = family_name == 'window-good'
    if regular_window: family_name = 'window'
    a,b = shifts(n)
    nominal = max(2, (11537*n+32000)//64000)
    g = nominal
    adaptive = family_name in ('adaptive','adaptive-heavy','divisible')
    if adaptive:
        g = cut_for_mask((1 << nominal)-1, nominal)
    if family_name in ('holes','holes-heavy'):
        adaptive = 'holes'
    if family_name == 'window':
        g = max(2, round(15.5*n/64))
    if n//2-2*g == 1:
        g -= 1
        nominal = min(nominal,g)
    if n//2 < 2*g:
        g = n//4
        nominal = min(nominal,g)
    if n//2-2*g == 1:
        g -= 1
        nominal = min(nominal,g)
    data = dict(n=n, cut=nominal if adaptive else g, adaptive=adaptive)
    eyes = identity(g)
    U,V = variants(g).get(family_name,(eyes,eyes))
    if family_name == 'independent':
        U, V = random_gl(g,rng), random_gl(g,rng)
    if family_name in ('extremal','extreme-divisible'):
        g,R = extremal_family(n,rng)
        U = V = identity(g)
        data['cut'] = g if family_name=='extreme-divisible' else max(1,min(g,round(20*n/64)))
    else:
        R = family(n,U,V,rng)
    invariants = audit(n,U,V,R)
    L = random_gl(n,rng)
    H = [lin(L,r) for r in R]
    mask = (1 << n)-1
    K1,K2,G = rng.getrandbits(n)|1,rng.getrandbits(n)|1,rng.getrandbits(n)
    if n == 64:
        K1,K2,G = 0xbf58476d1ce4e5b9,0x94d049bb133111eb,0x9e3779b97f4a7c15
    if family_name == 'asymmetric':
        data['cut'] = [g,max(1,g-1)]
        data['omit'] = [1 << (n-g+g//2),0]
        K1 = mask
    if family_name == 'affine':
        # Physical linear forms pin alternate sites on opposite private variables.
        data['private_pins'] = [[[1 << i,0] for i in range(n-g,n,2)],
                                [[0,1 << i] for i in range(n-g+1,n,2)]]
    if family_name == 'affine-free':
        data['private_pins'] = [[],[]]
    if family_name == 'independent':
        data['pairs'] = [[n-g+i, n-g+(i+1)%g] for i in range(g)]
    if family_name == 'unequal':
        data['cut'] = [g,g-1]
    if family_name == 'interior':
        data['omit'] = [1 << (n-g+g//2)] * 2
    if family_name in ('divisible','extreme-divisible'):
        e = max(1, round(17*n/64) if family_name == 'extreme-divisible' else round(n/16))
        G = ((rng.getrandbits(n) | 1) << (a+e)) & mask
        data['stride_bits'] = e
    if family_name in ('window','extremal'):
        e = max(3, round((30 if family_name=='extremal' else 20)*n/64))
        d = max(2, round((15.5 if family_name=='extremal' else 13.5)*n/64))
        data['stride_window'] = [e,d]
        sel = (1 << e)-1
        G &= ~(sel | (sel << a))
        step0, step1 = (-1,1) if (n % 3) else (1,-1)
        G |= (step0 & sel) | ((step1 & sel) << a)
    if family_name == 'multi':
        # A residual identity eigenvector gives a deterministic second output for G=0.
        for _ in range(2000):
            R = family(n,U,V,rng)
            ker = Elim([x ^ y for x,y in zip(R,identity(n))]).kernel
            if ker: break
        if not ker: raise AssertionError('missing dense collision fixture')
        H = [lin(L,r) for r in R]
        invariants = audit(n,U,V,R)
        G = 0
    if sharp:
        K1 = 3
        if family_name == 'asymmetric': K2 = 5
    data.update(K1=K1, K2=K2, G=G)
    if family_name in ('adaptive-heavy','holes-heavy'):
        k = nominal
        bet = CUT_BET
        if adaptive == 'holes':
            bet = (9,7,8)
            while cut_for_mask((1 << k)-1,k,bet) > nominal: k -= 1
        for _ in range(100000):
            seed = rng.getrandbits(n)
            x = mix(seed,n,K1,K2)
            z = (x ^ mix(seed+G,n,K1,K2)) >> (n-k)
            if cut_for_mask(z,k,bet) > k: break
        else: raise AssertionError('could not plant a larger cut')
    else:
        seed = rng.getrandbits(n)
        if family_name in ('window','extremal'):
            # Alternate which side of the physical partition carries the planted seed.
            d = data['stride_window'][1]
            if regular_window:
                field = ((1 << d)-1) * (1 + (1 << a))
                seed = (seed & ~field) | ((1 << (d-1)) * (1 + (1 << a)))
            elif n % 2 == 0:
                seed = (seed & ~((1 << d)-1)) | (((1 << d)-1) if step0==1 else 0)
            else:
                seed &= ~((1 << d)-1)
                seed |= 1 << (d-1)
        x = mix(seed,n,K1,K2)
    target = lin(L,x) ^ lin(H,mix(seed+G,n,K1,K2))
    if name == 'uniform': target = rng.getrandbits(n)
    data['rows'] = rows(L,H,target)
    section = None
    if n == 64:
        if name == 'multi':
            free = min(ker,key=int.bit_count)
        else:
            free = ((1 << g)-1) << (n-g)
        if family_name in ('extremal','extreme-divisible'):
            free = ((1 << 12)-1) << (n-12)
        if family_name == 'dual':
            free |= ((1 << (19-g))-1) << (n//2-g)
        for j in rng.sample(range(n),n):
            if free.bit_count() >= 19: break
            free |= 1 << j
        fixed = mask ^ free
        section = [fixed,x & fixed]
        data['section'] = section
    ref,count = reference(n,K1,K2,G,L,H,target,section)
    got,stats = solve(data,exe)
    assert got == ref, (n,name,len(got),len(ref),got[:5],ref[:5],stats)
    assert name == 'uniform' or seed in got
    if name == 'multi': assert len(got) >= 2
    print(n,name,count,len(got),*stats,*invariants,sep=',',flush=True)


if __name__ == '__main__':
    arg = argparse.ArgumentParser()
    arg.add_argument('widths',type=int,nargs='*')
    arg.add_argument('--cases',nargs='+')
    args = arg.parse_args()
    with TemporaryDirectory(dir=HERE) as tmp:
        exe = compile_worker(tmp)
        print('n,case,oracle_points,answers,products,left_records,right_records,proposals,exception_scans,windows,quadrants,bottom_prefixes,crossed')
        for n in args.widths or [*range(12,25),64]:
            names = args.cases or ['adaptive','holes','affine','affine-free','extremal','transposition','shift','triangular','orthogonal','independent','asymmetric','divisible','window','uniform']
            if n in (16,24,64) and not args.cases:
                names += [name+'-grid' for name in ('adaptive','holes','affine','affine-free','extremal','transposition','shift','triangular','orthogonal','independent','asymmetric','divisible','window')]
            if n == 64 and not args.cases: names += ['adaptive-heavy','holes-heavy','dual-grid','window-good-grid','extreme-divisible-grid','partial-grid','unequal-grid','interior-grid','multi']
            for name in names: instance(n,name,exe)
