from pathlib import Path
import subprocess,json
with Path('join_checks.jsonl').open('w',buffering=1) as out:
    for n in range(12,29):
        k=max(1,((30*n+32)//64)//4)
        fam=['regular','singular'][n%2]
        cmd=['./join',str(n),str(k),str(n),str(104729*n),fam]
        data=json.loads(subprocess.check_output(cmd))
        print(json.dumps(data),file=out)
    for k,fam,seed in [(5,'regular',617),(7,'singular',181),(8,'regular',971),(5,'overlap',211)]:
        print(subprocess.check_output(['./join','64',str(k),'19',str(seed),fam],text=True).strip(),file=out)
with Path('short_join_checks.jsonl').open('w',buffering=1) as out:
    for n in [*range(12,29),64,64]:
        b=(27*n+32)//64
        k=max(2,b//2)
        g=min(5,(1<<k)-1)
        fam='singular' if n%2 else 'regular'
        cmd=['./join',str(n),str(k),str(n if n<64 else 26),str(9209*n),fam,str(g)]
        record=json.loads(subprocess.check_output(cmd))
        record['g']=g
        print(json.dumps(record),file=out)
        if n==64:
            cmd[-2]='overlap'
            record=json.loads(subprocess.check_output(cmd))
            record['g']=g
            print(json.dumps(record),file=out)
            break
