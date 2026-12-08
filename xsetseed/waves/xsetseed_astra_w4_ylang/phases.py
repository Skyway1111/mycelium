from pathlib import Path
import importlib.util
path = Path('../xsetseed_astra_w3_lll/lattice.py')
spec = importlib.util.spec_from_file_location('lattice',path)
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
with open('phases.txt','w') as out:
    for n in [*range(12,29),64]:
        a=(30*n+32)//64
        for k in sorted({max(1,a//4),2} if n!=64 else {5,7,8}):
            c=module.certificate(n,k,True)
            print(n,k,*[x for row,rad in zip(c['basis'],c['radii'])
                        for x in (row[0],min(rad,c['modulus']//2))],file=out)

with open('short_phases.txt','w') as out:
    for n in [*range(12,29),64]:
        a,b=(30*n+32)//64,(27*n+32)//64
        k=max(2,b//2)
        m=1<<(n-k)
        coeff=[1]+[(pow(module.K1,-1,m)<<max(0,n-k-i))%m for i in range(b,n,b)]
        weights=[(1<<k)-1]+[(1<<(n-i-max(0,n-k-i)))-1 for i in range(b,n,b)]
        rows=[coeff]+[[0]+[m*int(j==i) for j in range(2)] for i in range(2)]
        reduced=module.lll([[a*w for a,w in zip(row,weights)] for row in rows])
        values=[]
        for row in reduced:
            q=abs(row[0]//weights[0])
            values.extend([q,min(sum(map(abs,row)),m//2)])
        print(n,k,*values,file=out)
