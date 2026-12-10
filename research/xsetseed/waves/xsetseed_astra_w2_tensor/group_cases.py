from cosets import *
from network import basis,combine
import subprocess
def run(n,kind):
 rng=random.Random(38001+n);m=mask(n);a=(30*n+32)//64;b=(27*n+32)//64
 dat=json.load(open(f'../xsetseed_astra_way2/input{n}.json'));u=int(dat['planted'],16)
 rows=[int(x,16) for x in dat['rows']]
 if kind=='singular':rows=[(1<<i)|(rng.getrandbits(n//2)<<n) for i in range(n)]
 if kind=='both_deficient':
  def independent(k):
   v=[]
   while len(v)<k:
    z=rng.getrandbits(n)
    if len(basis(v+[z]))>len(v):v.append(z)
   return v
  raw=independent(n//2)+[v<<n for v in independent(n//2)]
  rows=[combine(raw,r) for r in independent(n)]
  assert len(basis(rows))==n and len(basis([v&m for v in rows]))==len(basis([v>>n for v in rows]))==n//2
 p=Path(f'input{n}_{kind}.txt');p.write_text(''.join(f'{q&m:x} {q>>n:x}\n' for q in rows))
 def F(u):y=K1*xs(u&m,a)&m;return K2*xs(y,b)&m
 t=apply(rows,F(u)|(F(u+G)<<n))
 free=m
 h=5 if n==64 else min(3,n//2-b+1)
 if n==64:
  free=0
  for j in range(64-h,64):free|=chain(j,a)
  for j in range(64):
   free|=1<<((j*13)%64)
   if free.bit_count()==23:break
 args=['./group_solve',str(n),str(h),hex(t),str(p),hex(free),hex(u),'verify']
 out=subprocess.check_output(args,text=True).strip();assert hex(u)[2:] in out.split('solutions')[1].split()
 return dict(command=args,result=out)
if __name__=='__main__':Path('group_cases.json').write_text(json.dumps([run(n,k) for n in (12,16,20,64) for k in ('dense','singular','both_deficient')],indent=1)+'\n')
