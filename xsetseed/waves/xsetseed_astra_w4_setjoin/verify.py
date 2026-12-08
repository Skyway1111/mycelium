"""Run one deterministic cohort with each completed case written immediately."""
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
mode = sys.argv[1]
if mode == "native":
    cases = [(64,k,22) for k in range(4,11)]
elif mode == "domains":
    cases = [(n,min(max(1,(30*n+32)//64//4),n-2*((27*n+32)//64)),n) for n in range(12,29)]
else:
    raise SystemExit("choose native or domains")
with (root / (mode+".jsonl")).open("w", buffering=1) as out:
    for n,k,p in cases:
        for family in ("singular", "regular"):
            subprocess.run([root/"audit",str(n),str(k),str(p),family,"812",root/"directions.txt"], stdout=out, check=True)
