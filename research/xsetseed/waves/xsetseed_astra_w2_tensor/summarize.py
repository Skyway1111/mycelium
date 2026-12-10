import csv,json,math
from pathlib import Path
from collections import Counter
from audit import sections
def summarize():
 data=[]
 for n in (12,16,20,24,28):
  f=lambda s:list(csv.DictReader(open(s)))
  lo=(1<<(n//2))-1;full=(1<<n)-1
  for w in (0,1):
   out={}
   for p in (f'cuts{n}_{w}.csv',f'windows{n}_{w}.csv'):
    for row in f(p):
     l,h,im=(int(row[k]) for k in ('left','right','image'));out[l,h]=im
   wins=f(f'windows{n}_{w}.csv')
   path=Path(f'witness{n}_{w}.csv')
   if path.exists():
    for row in csv.reader(path.open()):
     _,_,l,h,im=map(int,row);out[l,h]=im
   if n==12:
    _,_,total,first,allscore,_,best,nonpref,_=map(int,Path(f'all12_{w}.csv').read_text().split(','))
    out[best&full,best>>n]=nonpref
   global_min=None
   if n==12:global_min=dict(image=allscore,left=hex(first&full),right=hex(first>>n))
   if n==16:
    for fcert in [Path(f'cert16_{w}.csv'),Path(f'nonprefix16_{w}.csv')]:
     if not fcert.exists() or not fcert.stat().st_size:continue
     row=next(csv.reader(fcert.open()));ms=int(row[6]);val=int(row[5])
     if fcert.name.startswith('cert'):global_min=dict(image=val,left=hex(ms&full),right=hex(ms>>n))
     if ((ms&full)&((ms&full)+1) or (ms>>n)&((ms>>n)+1)):out[ms&full,ms>>n]=val
    if not w:
     for row in csv.reader(open('neighbors16_0.csv')):
      _,_,l,h,im=map(int,row);out[l,h]=im
   im,l,h=min((im,l,h) for (l,h),im in out.items())
   closed=int(json.load(open('closure.json'))[[12,16,20,24,28].index(n)]['mask'],16)
   bestwindow=min(wins,key=lambda r:int(r['image']))
   data.append(dict(n=n,w=w,candidates=len(out),exhaustive_all_subsets=n<=16,global_minimum=global_min,left=hex(l),right=hex(h),image=im,nonprefix_best_fraction=im/(1<<n),high=out[lo<<(n//2),lo<<(n//2)],mid=out[lo<<(n//4),lo<<(n//4)],lowhigh=out[lo,lo<<(n//2)],closed=out[closed,closed],windows_scored=len(wins),window_best=int(bestwindow['image']),window_witness=[hex(int(bestwindow[j])) for j in ('left','right')]))
 Path('projections.json').write_text(json.dumps(data,indent=1)+'\n')
 Path('native_projections.json').write_text(json.dumps(sections(),indent=1)+'\n')
if __name__=='__main__':summarize()
