from collections import defaultdict
import heapq,json,math,sys
from pathlib import Path
def run(m):
 fac={i:frozenset(q) for i,q in enumerate(m['factors'])};nextid=len(fac);inc=defaultdict(set)
 for i,q in fac.items():
  for j in q:inc[j].add(i)
 weights=[math.log2(v) for v in m['dom']]
 def size(q):return sum(weights[v] for v in q)
 heap=[]
 def push(i,j):
  if j<i:i,j=j,i
  q=fac[i]|fac[j];shared=fac[i]&fac[j]
  gain=sum(weights[v] for v in shared if len(inc[v])==2)
  heapq.heappush(heap,(size(q)-gain, size(q),i,j))
 for i,fi in fac.items():
  for j in set().union(*(inc[v] for v in fi)):
   if j>i:push(i,j)
 moves=[];peak=space=0
 while len(fac)>1:
  while heap and (heap[0][-1] not in fac or heap[0][-2] not in fac):heapq.heappop(heap)
  if heap:_,_,i,j=heapq.heappop(heap)
  else:i,j=list(fac)[:2]
  q=fac.pop(i)|fac.pop(j);out=set()
  for v in q:
   inc[v].discard(i);inc[v].discard(j)
   if inc[v]:out.add(v);inc[v].add(nextid)
  peak=max(peak,size(q));space=max(space,size(out));moves.append([i,j])
  fac[nextid]=frozenset(out)
  for k in set().union(*(inc[v] for v in out))-{nextid}:push(k,nextid)
  nextid+=1
 return dict(operations_width=peak,table_width=space,path=moves)
if __name__=='__main__':
 for f in sys.argv[1:]:
  m=json.load(open(f));v=run(m);Path(f.replace('.json','_pairs.json')).write_text(json.dumps(v,separators=(',',':')))
  print(f,v['operations_width'],flush=True)
