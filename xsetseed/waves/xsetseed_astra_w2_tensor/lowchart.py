import itertools,subprocess,csv
from pathlib import Path
def cost(m):return m.bit_count()*2+(m&1023).bit_count()
def run():
 out=Path('lowchart64.csv').open('w',buffering=1);out.write('k,left_y,right_y,distinct,v_pairs\n')
 for k in range(11,15):
  full=(1<<k)-1;old=2047
  cand=[]
  for drop in range(3):
   for bits in itertools.combinations(range(11),drop):
    base=old^sum(1<<j for j in bits)
    for m in range(1<<(k-11)):
     s=base|(m<<11)
     if s.bit_length()!=k or cost(s)>32:continue
     # Test maximal choices. Every unfilled coordinate is charged as unconstrained.
     if any(not s>>i&1 and cost(s|1<<i)<=32 for i in range(k)):continue
     cand.append((s,s))
  if k>11:
   s=(old^(1<<10))|(1<<(k-1));cand+=[(s,old),(old,s)]
  p=subprocess.run(['./lowchart','64',str(k)],input=''.join(f'{l} {r}\n' for l,r in sorted(set(cand))),capture_output=True,text=True,check=True)
  out.write(p.stdout)
if __name__=='__main__':run()
