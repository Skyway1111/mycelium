"""One bounded SM120 correctness smoke. Cumulative GPU-process wall time is capped at 1.95 s."""
import os
import random
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BIN = ROOT / ".build"
MASK = (1 << 64) - 1


def signed(x):
    x &= MASK
    return x if x < (1 << 63) else x - (1 << 64)


def reference(seed, x, z):
    result = subprocess.check_output([BIN / "reference", str(seed), str(x), str(z)], text=True)
    return int(result.split("decorationSeed = ")[1])


def main():
    rng = random.Random(508018)
    silver, golden = 0x6A09E667F3BCC909, 0x9E3779B97F4A7C15
    seam = ((-golden & MASK) ^ silver) >> 4
    cases = [(64, 8185, 23, 2, 1000), (128, seam - 320, 640, 15, 2049),
             (625, (1 << 60) - 129, 129, 7, 8193), (1875000, 8177, 49, 0, 1000),
             (128, 1, 1, 9, 1000000)]
    budget = 1.95
    total = 0
    with tempfile.TemporaryDirectory(dir=BIN) as tmp:
        targets = Path(tmp) / "targets.txt"
        for r, start, count, nibble, m in cases:
            plants = set()
            for i in sorted({0, count - 1, *(rng.randrange(count) for _ in range(30))}):
                s = signed(((start + i) << 4) | nibble)
                x, z = rng.randint(-r, r), rng.choice([-r, r])
                plants.add((reference(s, x, z), s, x, z))
            ds = {p[0] for p in plants}
            while len(ds) < m:
                ds.add(signed((rng.getrandbits(60) << 4) | nibble))
            with targets.open("w") as f:
                f.writelines(f"{d}\n" for d in ds)
            args = ["find", "@" + str(targets), str(r), str(start), str(count), "--non-origin"]
            def run(name, timeout=None):
                res = subprocess.run([BIN / name, *args], capture_output=True, text=True,
                                     timeout=timeout, check=True, env=dict(os.environ, OMP_NUM_THREADS="2"))
                return sorted(tuple(map(int, row.split())) for row in res.stdout.splitlines())
            cpu = run("finder")
            begin = time.monotonic()
            gpu = run("lattice_finder_v2", budget - total)
            elapsed = time.monotonic() - begin
            total += elapsed
            if cpu != gpu or not plants.issubset(cpu):
                raise RuntimeError((plants - set(cpu), set(cpu) ^ set(gpu)))
            for d, s, x, z in gpu:
                if reference(s, x, z) != d:
                    raise RuntimeError((d, s, x, z))
            print(f"R={r} start={start} count={count} targets={m} planted={len(plants)} "
                  f"cpu_gpu_reference={len(gpu)} process_ms={1000 * elapsed:.2f}")
    if total >= budget:
        raise RuntimeError("smoke budget exceeded")
    print(f"total_gpu_process_ms={1000 * total:.2f}")


if __name__ == "__main__":
    main()
