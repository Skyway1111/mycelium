"""Compare exact hit sets over identical world intervals. Run after build.sh."""
import csv
import random
import re
import subprocess
from measure import launch, DEC

MASK=(1<<64)-1
X=0x6a09e667f3bcc909
G=0x9e3779b97f4a7c15
rng=random.Random(0xc0ffee)

def forward(seed,x,z):
    out=subprocess.check_output(['build/forward',str(seed),str(x),str(z)],text=True)
    return int(re.search(r'decorationSeed = (-?\d+)',out)[1]) & MASK

def fixed(x,z):
    if x==z==0: return 64
    v=x|z
    return 4+(v&-v).bit_length()

def check(writer,label,s,x,z,span,methods,plant=True):
    dec=forward(s,x,z) if plant else s
    f=fixed(x,z)
    width=1<<span
    lo=s//width*width
    ref=launch('ref120',dec,x,z,lo>>5,width>>5,512)[1]
    stock=launch('ref86',dec,x,z,lo>>5,width>>5,512)[1]
    assert ref==stock,(label,ref,stock)
    for m in methods:
        if f<=span:
            start,n=lo>>f,width>>f
        else:
            residue=(dec^((x+z)<<4))&((1<<f)-1)
            candidate=(lo>>f<<f)|residue
            start,n=lo>>f,int(lo<=candidate<lo+width)
        hits=launch(m,dec,x,z,start,n,128)[1]
        assert hits==ref and (not plant or s in hits),(label,s,f,dec,ref,m,hits)
        writer.writerow([label,x,z,s,dec,f,lo,width,m,len(hits),' '.join(map(str,hits))])

def main():
    with open('logs/verification.csv','w',buffering=1) as out:
        writer=csv.writer(out)
        writer.writerow('case x z source_seed_or_target dec fixed world_begin world_count method hit_count hits'.split())
        general=['auto','exact','early','compact','foldFlex','mask2','maskQ']
        check(writer,'world28',1000,5,7,28,general)
        check(writer,'official',1000,5,7,33,general+['tileF','prmt','bound16','mask8'])
        check(writer,'empty',DEC^0x1000,5,7,33,general,False)
        pairs=[(-5,-7),(42,-18),(-2,6),(2,8),(1,256),(512,3),
               (0,127),(0,-1024),(117,0),(-256,0),(0,0),
               (1875000,-1875000),(-1874999,1874998),(1<<20,1<<20)]
        for i in range(40):
            x,z=pairs[i] if i<len(pairs) else (rng.randint(-1875000,1875000),rng.randint(-1875000,1875000))
            seed=rng.getrandbits(64)
            check(writer,'random'+str(i),seed,x,z,30,general)
        # Go through both sides of the u>>30 and (u+G)>>30 wrap, including u+G at 2^64.
        for i in range(21):
            b=(rng.getrandbits(34)<<30) if i<14 else 0
            delta=[-33,-32,-1,0,1,31,32][i%7]
            u=(b+delta-(G if i>=7 else 0))&MASK
            check(writer,'carry'+str(i),u^X,5,7,30,general)
        for j,s in enumerate([0,1,31,32,2**63-1,2**63,MASK-31,MASK]):
            check(writer,'edge'+str(j),s,-5,7,29,general)
        for j,(s,x,z) in enumerate([(rng.getrandbits(64),-7,21),(rng.getrandbits(64),-4,8)]):
            check(writer,'exhaustive'+str(j),s,x,z,33,general)
        # Exercise the exact serial prefix and suffix around whole GPU tiles.
        for j in range(12):
            x,z=5,7
            seed=rng.getrandbits(64); dec=forward(seed,x,z)
            before=rng.randrange(1<<21); start=(seed>>5)-before
            n=(1<<25)+rng.randrange(1<<21)
            ref=launch('ref120',dec,x,z,start,n,512)[1]
            for m in general:
                hits=launch(m,dec,x,z,start,n,128)[1]
                assert hits==ref and seed in hits,(j,m,ref,hits)
                writer.writerow(['ragged'+str(j),x,z,seed,dec,5,start<<5,n<<5,m,len(hits),' '.join(map(str,hits))])
    print('Verified complete hit sets in logs/verification.csv')

if __name__=='__main__': main()
