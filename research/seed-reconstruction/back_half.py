#!/usr/bin/env python3
"""Back half: 128-bit Continentalness forkA (or forkB) -> xoro2_gpu twice -> unmix SplitMix64 -> exact world seed."""
import os, pathlib, subprocess, sys, time

MASK64 = (1 << 64) - 1
XRSR_MIX1 = 0xbf58476d1ce4e5b9
XRSR_MIX2 = 0x94d049bb133111eb
XRSR_INV1 = pow(XRSR_MIX1, -1, 1 << 64)
XRSR_INV2 = pow(XRSR_MIX2, -1, 1 << 64)
XRSR_SILVER = 0x6a09e667f3bcc909
XRSR_GOLDEN = 0x9e3779b97f4a7c15
HASH_CONT = (0x83886c9d0ae3a662, 0xafa638a61b42e8ad)
XORO2_BIN = os.environ.get(
    "XORO2_BIN",
    str(pathlib.Path(__file__).resolve().parent.parent / "decoration/waves/deco_w3_xoro_gpu_crusher/xoro2_gpu"),
)

def rotl64(x, k):
    return ((x << k) | (x >> (64 - k))) & MASK64

def mix64(a):
    a = ((a ^ (a >> 30)) * XRSR_MIX1) & MASK64
    a = ((a ^ (a >> 27)) * XRSR_MIX2) & MASK64
    return (a ^ (a >> 31)) & MASK64

def unmix64(a):
    a ^= a >> 31
    a ^= a >> 62
    a = (a * XRSR_INV2) & MASK64
    a ^= a >> 27
    a ^= a >> 54
    a = (a * XRSR_INV1) & MASK64
    a ^= a >> 30
    a ^= a >> 60
    return a & MASK64

def xoro_step_back(l2, h2):
    # Forward: h1 = h ^ l; l2 = rotl(l, 49) ^ h1 ^ (h1 << 21); h2 = rotl(h1, 28)
    h1 = rotl64(h2, 64 - 28)
    l_rot49 = l2 ^ h1 ^ ((h1 << 21) & MASK64)
    l = rotl64(l_rot49, 64 - 49)
    h = h1 ^ l
    return l, h

def run_xoro2(out0, out1):
    cmd = [XORO2_BIN, hex(out0), hex(out1)]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    states = []
    for line in res.stdout.splitlines():
        parts = line.split()
        if len(parts) == 2 and len(parts[0]) == 16 and len(parts[1]) == 16:
            try:
                states.append((int(parts[0], 16), int(parts[1], 16)))
            except ValueError:
                pass
    return states

def recover_seed_from_fork(fa_lo, fa_hi, is_b=False, noise_hash=HASH_CONT):
    t0 = time.time()
    calls = 0
    s1 = run_xoro2(fa_lo, fa_hi)
    calls += 1
    if is_b:
        # forkB is outputs 2,3 of nr -> step back twice from each preimage of (fb_lo, fb_hi)!
        s1 = [xoro_step_back(*xoro_step_back(l, h)) for (l, h) in s1]
    seeds = []
    for (nl, nh) in s1:
        xlo = nl ^ noise_hash[0]
        xhi = nh ^ noise_hash[1]
        s2 = run_xoro2(xlo, xhi)
        calls += 1
        for (rl, rh) in s2:
            s = unmix64(rl)
            if mix64((s + XRSR_GOLDEN) & MASK64) == rh:
                ws = (s ^ XRSR_SILVER) & MASK64
                seeds.append(ws)
    dt = time.time() - t0
    return seeds, calls, dt

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("usage: back_half.py <fork_lo> <fork_hi> [--b]")
        sys.exit(1)
    lo = int(sys.argv[1], 0)
    hi = int(sys.argv[2], 0)
    is_b = "--b" in sys.argv[3:]
    seeds, calls, dt = recover_seed_from_fork(lo, hi, is_b=is_b)
    print(f"Found {len(seeds)} seed(s) in {dt:.3f}s ({calls} xoro2_gpu calls):")
    for ws in seeds:
        ws_signed = ws if ws < (1 << 63) else ws - (1 << 64)
        print(f"  world_seed = {ws} (signed: {ws_signed}, hex: {ws:#018x})")
