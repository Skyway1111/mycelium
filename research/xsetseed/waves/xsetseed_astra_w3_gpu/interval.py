import json
D=json.load(open('../xsetseed_astra_comb4/diagram36.json')); N=1<<36;G=0x9e3779b97f4a7c15;B=(1<<35)-2
def outer(lo,hi,last):
 def rec(j,bit,p):
  top=p+(1<<(bit+1))-1
  if not j or p>hi or top<lo:return
  if j==1:return min(hi,top) if last else max(lo,p)
  idx,j0,j1=D['nodes'][j]
  for d in ([1,0]if last else[0,1]):
   v=rec((j0,j1)[d] if idx==bit else j,bit-1,p+(d<<bit))
   if v is not None:return v
 return rec(D['root'],35,0)
a=G-B;z=G+B
for direction in (False,True):
 s=[]
 for k in range(a//N,z//N+1):
  v=outer(max(0,a-k*N),min(N-1,z-k*N),direction)
  if v is not None:s.append(v+k*N-G)
 print(s)
