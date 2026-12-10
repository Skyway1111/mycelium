"""Exercise the public matrix-file path with an independently constructed affine chart."""
import csv
import sys
from pathlib import Path
from random import Random
import subprocess

HERE=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(HERE.parent/'xsetseed_astra_w23_concrete_and_stride'))
from public_cases import G,M,SILVER,apply,chart,insert,inv,masks,mix

def main():
    rng=Random(240237);bits=17
    with (HERE/'file-verified.csv').open('w') as out:
        w=csv.writer(out,lineterminator='\n');w.writerow('family mode method start bits shared hits'.split())
        for name in ['dense','singular','overlap','left','multi']:
            L,H,R=masks(rng),masks(rng),masks(rng);u=rng.getrandbits(64);x=mix(u);y=mix(u+G)
            if name=='singular':L[:2]=[0,0];H[2:4]=[0,0]
            if name=='overlap':H=L
            if name=='left':H=[0]*64
            if name=='multi':
                other=(inv(y^1)-G)&M;cols=[x^mix(other)];basis={};assert insert(basis,cols[0],0)[0]
                while len(cols)<64:
                    value=rng.getrandbits(64)
                    if insert(basis,value,0)[0]:cols.append(value)
                pairs=[(r,sum(((r&v).bit_count()&1)<<i for i,v in enumerate(cols))) for r in R]
            else:pairs=[(apply(L,r),apply(H,r)) for r in R]
            rows=[(l,h,((l&x).bit_count()^(h&y).bit_count())&1) for l,h in pairs]
            root,axes,shared=chart(rows,8,gpu=True);e={}
            for i,col in enumerate(axes):assert insert(e,col,1<<i)[0]
            independent,rep=insert(e,root^(x|(y<<64)),0);assert not independent
            origin=(rep>>bits)<<bits
            for at in [origin,origin^(1<<bits)]:
                v=root^apply(axes,at);ref=[]
                for n in range(1<<bits):
                    plant=(inv(v>>64)-G)&M
                    if mix(plant)==v&M:ref.append(plant)
                    if n+1<1<<bits:v^=axes[((n+1)&-(n+1)).bit_length()-1]
                assert (u in ref)==(at==origin)
                if name=='multi' and at==origin:assert other in ref
                for mode,method in [('scan','S7mixsep'),('minecraft','J8e4')]:
                    def unfold(z):return (z^(z<<31)^(z<<62))&M if mode=='minecraft' else z
                    path=HERE/'build/file-audit.matrix'
                    path.write_text(''.join(f'{unfold(l):016x} {unfold(h):016x} {b}\n' for l,h,b in rows))
                    got=subprocess.check_output([HERE/'build/gpu','--'+mode,method,path,str(at),str(bits)],cwd=HERE,text=True)
                    if mode=='minecraft':values=[(int(v)&M)^SILVER for v in got.split()]
                    else:values=[int(v,16) for v in got.split()]
                    assert sorted(values)==sorted(ref),(name,method,at,ref,values)
                    w.writerow([name,mode,method,at,bits,shared,len(ref)])
if __name__=='__main__':main()
