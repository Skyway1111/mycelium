"""Exact opposite-prefix reporter. Matrix rows and bit positions use little-endian order."""
import argparse
import json
import os
from pathlib import Path
from subprocess import run
import sys
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "xsetseed_astra_w22_saddle_bridge"))
from shared import Elim, decompose, frequencies, lin, shifts
from anchors import runs
from separation import phase_checks


def number(x):
    return int(x, 0) if isinstance(x, str) else int(x)


CUT_BET = (302,248,275)


def cut_for_mask(z, k, bet=CUT_BET):
    # After a mismatch the next arithmetic XOR bit is a fair coin.
    active = z & ((1 << (k - 1)) - 1)
    ones = (active & (z >> 1)).bit_count()
    zeros = active.bit_count() - ones
    up, down, total = bet
    num, den = up**ones * down**zeros, total**(ones + zeros)
    d = max(0, num.bit_length() - den.bit_length())
    return k + d - int(d > 0 and num < (den << d))


def columns(n, rows):
    if len(rows) != n:
        raise ValueError("expected n observation rows")
    left, right, target = [0] * n, [0] * n, 0
    for r, row in enumerate(rows):
        a, b, t = map(number, row)
        if not (0 <= a < 1 << n and 0 <= b < 1 << n and t in (0, 1)):
            raise ValueError("invalid observation row")
        target |= t << r
        for cols, word in ((left, a), (right, b)):
            while word:
                bit = word & -word
                cols[bit.bit_length() - 1] |= 1 << r
                word ^= bit
    return left, right, target


def fiber(n, left, right, target, section):
    eq = Elim(left + right)
    if len(eq.order) != n:
        raise ValueError("observation rows must have full rank")
    rem, origin = eq.reduce(target)
    assert not rem
    dirs = eq.kernel
    if section is not None:
        mask, val = map(number, section)
        if mask < 0 or mask >= 1 << n or val & ~mask:
            raise ValueError("invalid left-output section")
        sub = Elim([z & mask for z in dirs])
        rem, code = sub.reduce((origin ^ val) & mask)
        if rem:
            return None
        origin ^= lin(dirs, code)
        dirs = [lin(dirs, c) for c in sub.kernel]
    return origin, dirs


def split(dirs, signature):
    e = Elim([signature(z) for z in dirs])
    return ([lin(dirs, c) for _, c in e.pivots.values()],
            [lin(dirs, c) for c in e.kernel])


def window(n, G, config):
    if config is None:
        return 0, G, (0, 0, 1, 0, 1)
    e, d = map(number, config)
    a, _ = shifts(n)
    if not 0 < d < e <= min(a, n-a):
        raise ValueError("stride_window needs 0 < d < e <= min(a,n-a)")
    width, Q = 1 << e, 1 << d
    def centered(x):
        return ((x + width//2) % width) - width//2
    intervals = []
    for steps in ((centered(G),), (centered(G >> a), centered(G >> a) + 1)):
        lo = min(Q, max(0, -min(steps)))
        hi = max(lo, Q - max(0, max(steps)))
        intervals.extend((lo, hi))
    return e, G - G % width, (d, *intervals)


def grid(n, k1, k2, g, holes, e, window_e=0, d=0):
    a, b = shifts(n)
    N = 1 << n
    I, J = pow(k1, -1, N), pow(k2, -1, N)
    p = n - g
    axes = [(1 << e, max(1, 2 * ((1 << (n - a)) - 1) >> e))]
    if window_e:
        width = 1 << window_e
        W = 2 * ((1 << (n-a)) - 1)
        axes = [(1, (1 << d) - 1), (width, (W + width - 1) // width + 2)]
    for t in range(b, n, b):
        lo, hi = max(0, p - t), n - t
        if lo < hi:
            axes.append((I << lo, 2 * ((1 << (hi - lo)) - 1)))
    for lo, hi in runs(holes):
        axes.append((I * J << lo, 2 * ((1 << (hi - lo)) - 1)))
    common = min((s & -s).bit_length() - 1 for s, _ in axes)
    unit_index = next(i for i, (s, _) in enumerate(axes) if (s >> common) & 1)
    axes[0], axes[unit_index] = axes[unit_index], axes[0]
    modulus = N >> common
    unit = pow(axes[0][0] >> common, -1, modulus)
    scaled = [((s >> common) * unit % modulus, r) for s, r in axes]
    freq = frequencies(n - common, scaled)
    return common, [(f * unit % modulus, s) for f, s in freq]


def plans(data, n, k1, k2, G, origin, dirs):
    a, _ = shifts(n)
    e = number(data.get("stride_bits", 0))
    if not (0 <= e <= min(a, n - a)) or (e and G % (1 << (a + e))):
        raise ValueError("stride_bits requires divisibility by 2^(a+stride_bits)")
    window_e, _, bounds = window(n, G, data.get("stride_window"))
    if e and window_e:
        raise ValueError("choose one stride filter")
    policy = data.get("adaptive", False)
    if policy not in (False, True, "cut", "holes"):
        raise ValueError("adaptive must be false, true, 'cut', or 'holes'")
    adaptive = bool(policy)
    scaled = (11556132623408 if policy == "holes" else
              11536983429117 if adaptive else 11571082889976)
    cuts = data.get("cut", max(1, (scaled*n + 32*10**12) // (64*10**12)))
    if isinstance(cuts, int):
        cuts = [cuts, cuts]
    gl, gh = map(number, cuts)
    if not (1 <= gl < n and 1 <= gh < n):
        raise ValueError("high cuts must be in [1,n)")
    if adaptive and (gl != gh or "pairs" in data or "omit" in data or "private_pins" in data):
        raise ValueError("adaptive cuts use equal high widths and full positional pairing")
    core = gl if adaptive else 0
    if policy == "holes":
        while cut_for_mask((1 << core)-1, core, (9,7,8)) > gl:
            core -= 1
        scores = [cut_for_mask(z,core,(9,7,8))-core for z in range(1 << core)]
    else:
        scores = [cut_for_mask(z,core) for z in range(1 << core)] if adaptive else []
    for selection in sorted(set(scores)) if adaptive else [max(gl, gh)]:
        g = gl if policy == "holes" else selection
        pl, ph = (n - g, n - g) if adaptive else (n - gl, n - gh)
        low_l, low_h = (1 << pl) - 1, (1 << ph) - 1
        A, B, C, lifts = decompose(dirs, low_l, low_h << n)
        if lifts:
            # Assign invisible directions to one private variable. Low prefixes stay unary.
            A = A + lifts
        omit_l, omit_h = map(number, data.get("omit", (0, 0)))
        if policy == "holes":
            omit_l = omit_h = ((1 << selection)-1) << pl
        full = (1 << n) - 1
        if min(omit_l, omit_h) < 0 or ((omit_l | omit_h) & ~full or
                omit_l & low_l or omit_h & low_h):
            raise ValueError("holes must be inside each side's high cut")
        left_sites = set(i for i in range(pl, n) if not omit_l >> i & 1)
        right_sites = set(i for i in range(ph, n) if not omit_h >> i & 1)
        affine = "private_pins" in data
        sites, checks = [], []
        if affine:
            if "pairs" in data:
                raise ValueError("private_pins supplies its own product, without a pairing")
            pins_a, pins_b = data["private_pins"]
            def pinned(basis, rows):
                fields = [(number(l),number(h)) for l,h in rows]
                if any(x < 0 or x > full for pair in fields for x in pair):
                    raise ValueError("private pin outside the word pair")
                masks = [l | (h << n) for l,h in fields]
                return split(basis, lambda z: sum(((z & x).bit_count() % 2) << i for i,x in enumerate(masks)))
            ca,A = pinned(A,pins_a)
            cb,B = pinned(B,pins_b)
            C = C + ca + cb
            sites = sorted(left_sites) + [n+j for j in sorted(right_sites)]
            checks = phase_checks(n,sites,A,B)
        default_pairs = [(i, i) for i in sorted(left_sites & right_sites)]
        if not affine and not adaptive and "pairs" not in data:
            space = A + B
            def signature(j):
                return sum(((v >> j) & 1) << k for k, v in enumerate(space))
            groups = {}
            for j in sorted(right_sites, reverse=True):
                groups.setdefault(signature(n + j), []).append(j)
            exact = []
            for i in sorted(left_sites):
                choices = groups.get(signature(i))
                if choices:
                    j = i if i in choices else choices[-1]
                    choices.remove(j)
                    exact.append((i, j))
            l_used, h_used = {i for i, _ in exact}, {j for _, j in exact}
            default_pairs = exact + [(i, i) for i in sorted((left_sites - l_used) & (right_sites - h_used))]
        pairs = [tuple(map(number, pair)) for pair in ([] if affine else data.get("pairs", default_pairs))]
        for l, h in pairs:
            if l not in left_sites or h not in right_sites:
                raise ValueError("pairing must match distinct retained high sites")
            left_sites.remove(l)
            right_sites.remove(h)
        terms = pairs + [(l, -1) for l in sorted(left_sites)] + [(-1, h) for h in sorted(right_sites)]

        def tag(z):
            return sum((((z >> l) ^ (z >> (n + h))) & 1) << i for i, (l, h) in enumerate(pairs))
        fix_a, free_a = split(A, tag)
        fix_b, free_b = split(B, tag)
        if adaptive and (fix_a or fix_b):
            raise ValueError("adaptive mode requires coset-constant high XOR at every used cut")
        common, freq = grid(n, k1, k2, g, omit_l | omit_h, e, window_e, bounds[0])
        yield pl, ph, core, selection, scores, terms, common, freq, [C + fix_a + fix_b, free_a, free_b], (affine,sites,checks)


def compile_worker(directory):
    exe = Path(directory) / "reporter"
    run([os.environ.get("CXX", "c++"), "-std=c++20", "-O3", "-Wall", "-Wextra",
         str(HERE / "reporter.cpp"), "-o", str(exe)], check=True)
    return exe


def solve(data, executable):
    n = number(data["n"])
    if not 3 <= n <= 64:
        raise ValueError("supported widths are 3 through 64")
    mask = (1 << n) - 1
    k1, k2, G = (number(data[k]) & mask for k in ("K1", "K2", "G"))
    if not (k1 & k2 & 1):
        raise ValueError("multipliers must be odd")
    left, right, target = columns(n, data["rows"])
    chart = fiber(n, left, right, target, data.get("section"))
    if chart is None:
        return [], [0] * 5
    origin, dirs = chart
    a, b = shifts(n)
    output = []
    stats = [0] * 5
    window_e, center, bounds = window(n, G, data.get("stride_window"))
    for pl, ph, core, selection, scores, terms, common, freq, bases, (affine,sites,checks) in plans(data, n, k1, k2, G, origin, dirs):
        lines = [f"join {n} {a} {b} {k1} {k2} {G} {pow(k1,-1,1<<n)} {pow(k2,-1,1<<n)}",
                 " ".join(map(str, (center, *bounds))),
                 f"{pl} {ph} {core} {selection} {common} {origin & mask} {origin >> n}",
                 " ".join(map(str, [len(scores), *scores])), str(len(freq))]
        lines.extend(f"{f} {s}" for f, s in freq)
        lines.append(str(len(terms)))
        lines.extend(f"{l} {h}" for l, h in terms)
        lines.append(" ".join(map(str, (int(affine),len(sites),*sites,len(checks)))))
        lines.extend(" ".join(map(str,row)) for row in checks)
        for basis in bases:
            lines.append(str(len(basis)))
            lines.extend(f"{v & mask} {v >> n}" for v in basis)
        result = run([str(executable)], input="\n".join(lines) + "\n", capture_output=True,
                     text=True, check=True)
        output.extend(map(int, result.stdout.split()))
        stats = [x + y for x, y in zip(stats, map(int, result.stderr.split()), strict=True)]
    if window_e:
        fixed, val = map(number, data.get("section", [0,0]))
        words = [n, a, b, k1, k2, G, pow(k1,-1,1<<n), pow(k2,-1,1<<n), center, *bounds,
                 fixed, val, target, *left, *right]
        result = run([str(executable)], input="exception " + " ".join(map(str, words)),
                     text=True, capture_output=True, check=True)
        output.extend(map(int, result.stdout.split()))
        stats[4] = int(result.stderr)
    output.sort()
    return output, stats


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("instance", type=Path)
    arg.add_argument("--worker", type=Path)
    arg.add_argument("--stats", action="store_true")
    args = arg.parse_args()
    with TemporaryDirectory(dir=HERE) as scratch:
        answers, counts = solve(json.loads(args.instance.read_text()), args.worker.resolve() if args.worker else compile_worker(scratch))
    print(json.dumps(answers))
    if args.stats:
        print("products, left records, right records, proposals, exception scans", *counts, file=sys.stderr)
