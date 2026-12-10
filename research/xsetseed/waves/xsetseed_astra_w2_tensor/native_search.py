import subprocess,secrets,csv
from pathlib import Path
def run(ps,rep,path):
 with Path(path).open('w',buffering=1) as f:
  f.write('n,w,left,right,anchor,keep,tag,retained,occupied,seconds\n')
  p=subprocess.Popen(['./sections','64'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
  for _ in range(rep):
   for m in ps:
    p.stdin.write(f'1 {m} {m} {secrets.randbits(32)} 20 {secrets.randbits(12)}\n');p.stdin.flush()
    s=p.stdout.readline();assert s;f.write(s)
  p.stdin.close();assert p.wait()==0
if __name__=='__main__':
 ms=set()
 for k in (12,14,16,18,20,22):
  for begin in (27,32,36,64-(32-k)):
   ms.add((1<<k)-1|((1<<(32-k))-1)<<begin)
 for l in (9,10,11,12,13):
  for shift in (-2,0,2):
   m=32-l-10
   ms.add((1<<l)-1|((1<<m)-1)<<(27+shift)|((1<<10)-1)<<54)
 run(sorted(ms),1,'native_pilot.csv')
 rows=sorted(csv.DictReader(open('native_pilot.csv')),key=lambda r:int(r['occupied']))
 run([int(r['left']) for r in rows[:2]],16,'native_holdout.csv')
