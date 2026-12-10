"""Benchmark independent processes and keep their complete outputs for comparison."""
import argparse
import concurrent.futures
import fcntl
import json
from pathlib import Path
import random
import re
import subprocess
import time

HERE = Path(__file__).resolve().parent
LOG = HERE / "logs"
CPU = HERE / "cpu_solver"
if not CPU.is_file(): CPU = HERE.parent / "deco_w2_xoro_sub38_crusher" / "xoro2_solver"
MASK = (1 << 64) - 1
SEED = 0x32A5080


def outputs(lo, hi):
    def rot(x, n):
        return ((x << n) | (x >> (64 - n))) & MASK
    def out(l, h):
        return (rot((l + h) & MASK, 17) + l) & MASK
    t = lo ^ hi
    return out(lo, hi), out((rot(lo, 49) ^ t ^ (t << 21)) & MASK, rot(t, 28))


def targets():
    rng = random.Random(SEED)
    states = [(0xc936bbf7b4ee3280, 0xa625cbde537f4d96)]
    states.extend((rng.getrandbits(64), rng.getrandbits(64)) for _ in range(8))
    return [(s, outputs(*s)) for s in states] + [(None, (0xc0ccc0426b05194a,0xdc0d399225ef8c2f))]


def run(args):
    return subprocess.check_output([str(x) for x in args], text=True)


def cpu(pair, workers):
    pins = 9
    def shard(p):
        return run([CPU, "slice", *map(hex, pair), pins, p])
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        chunks = list(pool.map(shard, range(1 << pins)))
    counts = [0] * 42
    states = []
    for chunk in chunks:
        *hits, row = chunk.splitlines()
        counts = [a+b for a,b in zip(counts, map(int, row.split()[1:]), strict=True)]
        states.extend(hits)
    for d in range(pins):
        divisor = 1 << (pins-d)
        assert counts[d] % divisor == 0
        counts[d] //= divisor
    return '\n'.join(states + ['counts ' + ' '.join(map(str, counts))])


def measure(engine, ids, workers, binary=None, tag=None, grouped=False):
    lease = (LOG/"gpu.lock").open("a") if grouped and engine != "cpu" else None
    if lease: fcntl.flock(lease, fcntl.LOCK_EX)
    tag = tag or engine
    for i in ids:
        plant, pair = targets()[i]
        lock = (LOG/"gpu.lock").open("a")
        if engine != "cpu" and not lease: fcntl.flock(lock, fcntl.LOCK_EX)
        t = time.perf_counter_ns()
        if engine == 'cpu':
            result = cpu(pair, workers)
        elif engine in ('reference', 'collector'):
            result = run([HERE/engine, '-nl1', hex(pair[0]), '-nl2', hex(pair[1])])
        else:
            result = run([HERE/(binary or 'xoro2_gpu'), *map(hex, pair)])
        elapsed = time.perf_counter_ns() - t
        lock.close()
        (LOG/f'{tag}-{i}.txt').write_text(result)
        if engine in ('reference', 'collector'):
            assert 'Tested 1099511627776 inputs' in result and 'All batches finished.' in result
            matches = re.findall(r'result_lo:0x(\w+)\s+result_hi:0x(\w+)',result)
            nodes = (1 << 40)
        else:
            matches = re.findall(r'^([0-9a-f]+) ([0-9a-f]+)$',result,re.M)
            nodes = sum(map(int,re.search(r'^counts (.*)$',result,re.M)[1].split()))
        states = sorted((int(a,16),int(b,16)) for a,b in matches)
        assert all(outputs(*s)==pair for s in states)
        if engine != 'reference' and plant is not None: assert plant in states
        if engine not in ('reference','collector'): assert len(states) == len(set(states))
        row = dict(engine=tag, target=i, pair=list(map(hex,pair)), nanoseconds=elapsed,
                   nodes=nodes, raw_hits=len(states), states=[list(map(hex,s)) for s in sorted(set(states))])
        (LOG/f'{tag}-{i}.json').write_text(json.dumps(row,indent=2)+'\n')
        print(engine,i,elapsed/1e9,nodes,len(states),flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('engine', choices=['cpu','reference','collector','gpu'])
    p.add_argument('ids',nargs='*',type=int)
    p.add_argument('--workers',type=int,default=8)
    p.add_argument("--binary")
    p.add_argument("--tag")
    p.add_argument("--group",action="store_true")
    args=p.parse_args()
    measure(args.engine,args.ids or range(len(targets())),args.workers,args.binary,args.tag,args.group)
