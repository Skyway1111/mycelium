import itertools,random,sys,subprocess
from pathlib import Path
def mask(k):return (1<<k)-1
def cuts(n):
 m=n//2;b=(27*n+32)//64;full=mask(n)
 lo=mask(m); hi=lo<<m; mid=lo<<(m//2)
 chain=sorted(range(n),key=lambda j:(j%b,j))[:m]
 chain=sum(1<<i for i in chain)
 out={}
 def add(l,h,tag):
  assert l.bit_count()+h.bit_count()==n
  out.setdefault((l,h),tag)
 add(hi,hi,'high');add(mid,mid,'middle');add(lo,hi,'low_high');add(hi,lo,'high_low');add(chain,chain,'closed');add(full//3,full//3,'even');add((full//3)*2,(full//3)*2,'odd')
 for k in ([m-2,m-1,m,m+1,m+2] if n>=24 else range(1,n)):
  for ll in [False,True]:
   for hh in [False,True]:
    if ll and hh:continue
    add(mask(k)<<(0 if ll else n-k),mask(n-k)<<(0 if hh else k),'split')
 r=random.Random(947+n)
 for _ in range({12:40,16:40,20:32,24:8,28:3}[n]):
  bits=r.sample(range(2*n),n);z=sum(1<<i for i in bits)
  add(z&full,z>>n,'arbitrary')
 return out
def run(n,w):
 d=cuts(n)
 # Each mask is scored on the entire domain.
 file=Path(f'cuts{n}_{w}.csv')
 with file.open('w') as f:
  f.write('n,w,left,right,image,kind\n')
  p=subprocess.Popen(['./project',str(n),'measure',str(w)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
  for (l,h),tag in d.items():
   p.stdin.write(f'{l} {h}\n');p.stdin.flush()
   line=p.stdout.readline().strip();assert line;f.write(f'{line},{tag}\n');f.flush()
  p.stdin.close();assert p.wait()==0
if __name__=='__main__':run(*map(int,sys.argv[1:]))
