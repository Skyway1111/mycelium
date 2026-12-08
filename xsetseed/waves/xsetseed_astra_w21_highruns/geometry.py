"""Reciprocal cells for a displacement narrow modulo a power of two."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / 'xsetseed_astra_w20_universal_stride'
sys.path.insert(0, str(OLD))
from physical import grid, lll, det, shifts, w19


def progression_axes(n, g, k1, radius, period, count):
    """Offsets are in [-radius,radius] + period*[-count,count]."""
    p = n-g
    modulus = 1 << p
    _, b = shifts(n)
    rays, weights = [1], [radius]
    if count and period % modulus:
        rays.append(period % modulus)
        weights.append(count)
    inverse = pow(k1, -1, modulus)
    for distance in range(b, n, b):
        start, end = max(0, p-distance), n-distance
        if start < end:
            rays.append((inverse << start) % modulus)
            weights.append((1 << (end-start))-1)
    size = len(rays)
    generators = [rays] + [[modulus*int(i == j) for j in range(size)] for i in range(1, size)]
    reduced = lll([[a*w for a, w in zip(row, weights)] for row in generators])
    rows = [[a//w for a, w in zip(row, weights)] for row in reduced]
    assert abs(det(rows)) == modulus**(size-1)
    axes = []
    for row in rows:
        assert all((row[0]*ray-coord) % modulus == 0 for ray, coord in zip(rays, row))
        rad = min(modulus//2, sum(abs(a)*w for a, w in zip(row, weights)))
        if row[0] % modulus and rad < modulus//2:
            axes.append((abs(row[0]) % modulus, (rad-1).bit_length()))
    return axes or [(1,p)]


def zero_length(n, a, stride):
    hi = stride >> a
    return (hi & -hi).bit_length()-1 if hi else n-a


def choose(n, stride):
    a, b = shifts(n)
    sign, run = max(((s, zero_length(n,a,(s*stride) % (1<<n))) for s in (1,-1)),
                    key=lambda item: item[1])
    c = max(0, (run-a)//2)
    g = min((a+c)//4, n-2*b-c)
    if c < 1 or g < 0:
        return 1, a//4, 0, 0
    return sign, g, run, c


def physical_passes(n, k1, stride, g, run, c, sign=1):
    a, _ = shifts(n)
    seen, axes = grid(n, g, k1)
    if not c:
        return [(seen,axes,[])]
    oriented = (sign*stride) % (1<<n)
    if not (0<c<=run<=n-a and zero_length(n,a,oriented)>=run and seen & ((1<<c)-1)==(1<<c)-1):
        raise ValueError('unavailable reflected digit or incorrect zero run')
    digit = oriented % (1<<a)
    residue = 1<<run
    radius = (1<<(a+c)) + digit
    # The signed error is globally <= 2(2**(n-a)-1).
    count = (2*((1<<(n-a))-1)+radius)//residue
    narrow = progression_axes(n,g,k1,radius,residue,count)
    mask = (1<<c)-1
    reflected = [[[x] for x in range(mask+1)], [[(digit-1-y)&mask] for y in range(mask+1)]]
    return [(seen,narrow,[]),(seen,axes,[([(0,c)],reflected)])]
