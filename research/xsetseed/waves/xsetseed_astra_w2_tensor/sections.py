import secrets,subprocess,sys
from pathlib import Path
from support import record
m=2**32-1
hi=m<<32;mid=m<<16;even=(2**64-1)//3;closed=int(record(64)['mask'],16)
cases=[(1,closed,closed),(0,hi,hi),(1,hi,hi),(0,m,hi),(0,mid,mid),(1,even,even),(0,even,even),(1,mid,mid),(0,hi,m)]
cases.extend([(0,m,(m^(1<<31))|(1<<32)),(0,m,(m^(1<<31))|(1<<33)),(0,(m^(1<<31))|(1<<32),(m^(1<<31))|(1<<32)),(0,m,(m^1)|(1<<32)),(1,m,closed)])
scaled=(2**20-1)|((2**12-1)<<36)
cases.append((1,scaled,scaled))
if __name__=='__main__':
 if len(sys.argv)>2:cases=[cases[int(i)] for i in sys.argv[2:]]
 with open('sections64.csv','a',buffering=1) as out:
  if out.tell()==0:out.write('n,w,left,right,anchor,keep,tag,retained,occupied,seconds\n')
  p=subprocess.Popen(['./sections','64'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
  for rep in range(int(sys.argv[1])):
   for w,l,h in cases:
    line=f'{w} {l} {h} {secrets.randbits(32)} 20 {secrets.randbits(12)}'
    p.stdin.write(line+'\n');p.stdin.flush();s=p.stdout.readline();assert s;out.write(s)
  p.stdin.close();assert p.wait()==0
