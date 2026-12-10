import subprocess,sys,csv
from pathlib import Path
from support import record
n,w=map(int,sys.argv[1:]);m=n//2;full=(1<<n)-1;lo=(1<<m)-1;ch=int(record(n)['mask'],16)
def pair(x):return x|(x<<n)
starts=[pair(lo),pair(ch),pair(lo<<m//2)]
sample=min(n,{12:12,16:13,20:14,24:15,28:16}[n])
out=subprocess.check_output(['./search',str(n),str(w),str(sample)],text=True,input=''.join(f'{s}\n' for s in starts))
Path(f'search{n}_{w}.csv').write_text(out)
masks={int(row.split(',')[4]) for row in out.splitlines()}
masks=[(s&full,s>>n) for s in masks if ((s&full)&((s&full)+1) or (s>>n)&((s>>n)+1))]
data=''.join(f'{l} {h}\n' for l,h in masks)
val=subprocess.check_output(['./project',str(n),'measure',str(w)],input=data,text=True)
Path(f'witness{n}_{w}.csv').write_text(val)
