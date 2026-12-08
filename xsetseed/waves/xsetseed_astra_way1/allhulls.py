import subprocess,sys
from common import instance
for ns in sys.argv[1:]:
    n=int(ns)
    rows,d,t,seed,s=instance(n)
    subprocess.run(['./allhulls'],input=' '.join(map(str,[n,s,d,t,*rows])),text=True,check=True)

