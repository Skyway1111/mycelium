from pathlib import Path
from tempfile import NamedTemporaryFile
from math import gcd, isqrt
import json
import os
import subprocess
import sys
sys.dont_write_bytecode=True
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'xsetseed_astra_w4_setjoin'))
from directions import probes
import lattice

with (root/'growing.jsonl').open('w',buffering=1) as out:
    for n,Q,r1,r2 in [(16,3,1,1),(20,5,1,1),(24,7,1,2),(28,11,1,2),
                        (32,13,3,2),(48,53,3,2),(64,193,3,2)]:
        a,b=(30*n+32)//64,(27*n+32)//64
        k=min(max(1,a//4),n-2*b);B=1<<b
        assert gcd(r1,r2)==1 and all(Q%j for j in range(2,isqrt(Q)+1))
        u=pow(Q,-1,B)*r1%B
        p1=(Q*u-r1)//B
        I=u+B*(pow(Q,-1,B)*(r2-p1)%B)
        K1=(1<<(n-1))|pow(I,-1,B*B)
        assert K1*I%(B*B)==1
        lattice.K1=K1
        qs=list(probes(n,k))
        env=dict(os.environ,BITLIFT_K1=str(K1))
        with NamedTemporaryFile(dir=root,mode='w') as f:
            print(n,k,*qs,file=f,flush=True)
            row=json.loads(subprocess.check_output([root/'density',str(n),str(k),f.name],env=env))
            if n<=28:
                oracle=list(map(int,subprocess.check_output([root/'direct',f.name],env=env).split()))
                assert oracle==[n]+[row[key] for key in ('residue_3','residue_all','target_3','target_all')]
        print(json.dumps(dict(**row,K1=K1,I_mod_B2=I,Q=Q,r1=r1,r2=r2,axes=qs)),file=out)
