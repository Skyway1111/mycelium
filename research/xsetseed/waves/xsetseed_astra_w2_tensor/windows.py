import subprocess,sys
from pathlib import Path
n,w=map(int,sys.argv[1:]);m=n//2;lo=(1<<m)-1
d={}
for l in range(m+1):
 for r in range(m+1):
  if l or r:d[lo<<l,lo<<r]='balanced_window'
for k in range(1,n):
 for i,j in [(n-k,k),(0,k),(n-k,0)]:
  d[((1<<k)-1)<<i,((1<<(n-k))-1)<<j]='end_split'
f=Path(f'windows{n}_{w}.csv').open('w',buffering=1)
f.write('n,w,left,right,image,kind\n')
p=subprocess.Popen(['./project',str(n),'measure',str(w)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
for (l,h),kind in d.items():
 p.stdin.write(f'{l} {h}\n');p.stdin.flush();r=p.stdout.readline().strip();assert r;f.write(r+','+kind+'\n')
p.stdin.close();assert p.wait()==0
