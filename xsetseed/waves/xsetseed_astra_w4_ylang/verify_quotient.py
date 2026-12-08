from pathlib import Path
import subprocess
with Path('quotient_checks.jsonl').open('w',buffering=1) as f:
    for n in [*range(12,29),64]:
        a=(30*n+32)//64
        k=max(1,a//4)
        for kl,kh,q in [(k,k,(n-a)//2),(k,k+1,(23*n+32)//64)]:
            cmd=['./quotient',*[str(i) for i in (n,kl,kh,q,n if n<64 else 18)]]
            print(subprocess.check_output(cmd,text=True).strip(),file=f)
