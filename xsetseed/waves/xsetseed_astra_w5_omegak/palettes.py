from pathlib import Path
import sys
sys.dont_write_bytecode = True
root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parent / 'xsetseed_astra_w4_setjoin'))
from directions import probes

with (root / 'palettes.txt').open('w') as f:
    for n in [*range(12, 29), 32, 48, 64]:
        a, b = (30*n+32)//64, (27*n+32)//64
        k = min(max(1, a//4), n-2*b)
        print(n, k, *probes(n, k), file=f)
