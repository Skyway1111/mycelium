from pathlib import Path
import os, random, subprocess, json
root=Path(__file__).resolve().parent
n=12;m=(1<<n)-1;G=0x9e3779b97f4a7c15
def mix(x):
    x&=m;x=(x^(x>>6))*0xbf58476d1ce4e5b9&m
    return (x^(x>>5))*0x94d049bb133111eb&m
rng=random.Random(812)
rows=[(1<<i,rng.randrange(m+1)) for i in range(n)]
syndromes={}
for u in range(m+1):
    l,h=mix(u),mix(u+G)
    v=sum((((l&a).bit_count()+(h&b).bit_count())&1)<<j for j,(a,b) in enumerate(rows))
    syndromes.setdefault(v,[]).append(u)
targets=[next(t for t in range(m+1) if t not in syndromes),max(syndromes,key=lambda t:len(syndromes[t]))]
record=[]
for case,t in enumerate(targets):
    path=root/f'example{case}.txt'
    path.write_text(''.join(f'{a:x} {b:x} {(t>>j)&1}\n' for j,(a,b) in enumerate(rows)))
    for extra in ({},{'CLEAR_WINDOWS':'1'},{'COUPLED':'1'}):
        proc=subprocess.run([str(root/'solver'),'12','2','12','812','file',str(path)],
            env=dict(os.environ,**extra),text=True,capture_output=True,check=True)
        out=sorted(int(l,16) for l in proc.stdout.splitlines())
        assert out==syndromes.get(t,[])
        record.append(dict(target=t,mode=extra,solutions=out,counters=json.loads(proc.stderr)))
(root/'filechecks.json').write_text(json.dumps(record,indent=1)+'\n')

