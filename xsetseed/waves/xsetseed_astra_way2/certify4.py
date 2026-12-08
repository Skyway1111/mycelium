"""Check the exceptional weight-24 coset, then certify d4 exactly from the complete weight-23 list."""
import subprocess
from instance import *
rows=make(64)[0]
small=[int(l,16)|(int(h,16)<<64) for h,l in map(str.split,(ROOT/'exact19.txt').read_text().splitlines())]
small=[x for x in small if x.bit_count()<=18]
# A two-space of support 26 has one word <=17 and a second <=18 since d1=15.
witnesses={a|b for i,a in enumerate(small) for b in small[:i] if (a|b).bit_count()==26}
assert len(witnesses)==1
s=witnesses.pop();p=short(rows,s)
assert len(p)==2 and any(x.bit_count()%2 for x in p)
r=subprocess.run([str(ROOT/'supports'),'exact23.txt','4','40'],cwd=ROOT,capture_output=True,text=True,check=True)
assert r.stdout=='' and r.stderr.splitlines()[-1]=='4 40 0'
k,wt,h,l=(ROOT/'sub4_h41.txt').read_text().split()
mask=int(l,16)|(int(h,16)<<64)
assert mask.bit_count()==41 and len(short(rows,mask))==4
print(json.dumps(dict(d4=41,unique_d2_support=hex(s),d2_basis_weights=[x.bit_count() for x in p],k4_witness=hex(mask),levels=r.stderr.splitlines())))
