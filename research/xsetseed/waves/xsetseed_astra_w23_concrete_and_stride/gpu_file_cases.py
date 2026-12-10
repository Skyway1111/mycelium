"""Compare the CUDA matrix-file driver, including its generic chart, to an independent affine oracle."""
import csv
from random import Random
import subprocess
from public_cases import HERE, G, M, masks, chart, mix, inv, insert, apply

def main():
    rng=Random(23617);work=HERE/'tmp';bits=15;k=6
    with (HERE/'gpu-file-cases.csv').open('w') as f:
        out=csv.writer(f,lineterminator='\n');out.writerow('family shared start bits expected_solutions'.split())
        for family in ('dense','double_singular','same','left','right','collision'):
            L=masks(rng);H=masks(rng);transform=masks(rng)
            if family=='double_singular':L[:2]=[0,0];H[2:4]=[0,0]
            if family=='same':H=L.copy()
            if family=='left':H=[0]*64
            if family=='right':L=[0]*64
            plant=rng.getrandbits(64);x=mix(plant);y=mix(plant+G);point=x|(y<<64)
            if family=='collision':
                other=(inv(y^1)-G)&M;delta=mix(other)^x
                basis=[delta];span={}
                assert insert(span,delta,0)[0]
                while len(basis)<64:
                    v=rng.getrandbits(64)
                    if insert(span,v,0)[0]:basis.append(v)
                coeff=[(r,sum(((r&v).bit_count()%2)<<i for i,v in enumerate(basis))) for r in transform]
            else:coeff=[(apply(L,v),apply(H,v)) for v in transform]
            rows=[(a,b,((a&x).bit_count()^(b&y).bit_count())&1) for a,b in coeff]
            root,axes,c=chart(rows,k,gpu=True);p={}
            for i,col in enumerate(axes):assert insert(p,col,1<<i)[0]
            ok,rep=insert(p,root^point,0);assert not ok
            origin=(rep>>bits)<<bits
            path=work/'gpu-file.matrix';path.write_text(''.join(f'{a:016x} {b:016x} {t}\n' for a,b,t in rows))
            for start in (origin,origin^(1<<bits)):
                ref=[];base=root^apply(axes,start)
                for i in range(1<<bits):
                    pair=base^apply(axes,i);u=(inv(pair>>64)-G)&M
                    if (mix(u)|(mix(u+G)<<64))==pair:ref.append(u)
                if family=='collision' and start==origin:assert {other,plant}<=set(ref)
                output=subprocess.check_output([work/'native_gpu','--scan-center',path,str(start),str(bits)],cwd=HERE,text=True)
                assert sorted(int(z,16) for z in output.split())==sorted(ref) and (plant in ref)==(start==origin)
                out.writerow((family,c,start,bits,len(ref)))

if __name__=='__main__':main()
