import json
import subprocess
from pathlib import Path
instances=json.loads(Path('dense.json').read_text())
queries=[]
for rec in instances:
    if rec['n']>24: continue
    n=rec['n']
    B=[int(x,16) for x in rec['rows']]
    for name in ('lsb','ends'):
        cut=rec['profiles'][name][n//2]
        queries.append((name,n,int(cut['mask'],16),B,cut))
payload=''.join(' '.join(map(str,[n,S,*B]))+'\n' for _,n,S,B,_ in queries)
run=subprocess.run(['./enumerate'],input=payload,text=True,capture_output=True,check=True)
assert len(run.stdout.splitlines())==len(queries)
records=[]
for (name,n,S,_,cut),line in zip(queries,run.stdout.splitlines()):
    k,c,p,s,t=line.split()
    assert (int(k),int(c))==(n,S)
    assert int(p)==1<<cut['live_prefix_log2'] and int(s)==1<<cut['state_log2']
    records.append(dict(order=name,n=n,mask=S,prefixes=int(p),states=int(s),seconds=float(t)))
Path('midpoint.json').write_text(json.dumps(records,indent=1)+'\n')
