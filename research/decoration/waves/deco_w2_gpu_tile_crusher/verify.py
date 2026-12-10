import csv
import random
import subprocess
from pathlib import Path
from bench import forward, fixed, launch

mask=(1<<64)-1
silver=0x6a09e667f3bcc909
gold=0x9e3779b97f4a7c15

def reference(dec,x,z,*extra):
    cmd=list(map(str,['build/audit',dec,x,z,*extra]))
    return sorted(int(line.split()[1]) for line in subprocess.check_output(cmd,text=True).splitlines())

def ranking(world,f,b):
    u=world^silver
    taken=set(range(30-b,30))|set(range(60-b,60))
    digits=[(u>>j)&1 for j in sorted(taken)] + [(world>>j)&1 for j in range(f,64) if j not in taken]
    return sum(bit<<i for i,bit in enumerate(digits))

def numeric():
    source=Path('../deco_w1_gpu_crusher/logs/verification.csv')
    cases=list({tuple(r[k] for k in 'case x z source_seed_or_target dec fixed world_begin world_count'.split()) for r in csv.DictReader(source.open())})
    cases.sort()
    with open('logs/bounded.csv','w',buffering=1) as out:
        w=csv.writer(out);w.writerow('case x z plant_or_target dec f first_world worlds method seeds'.split())
        for label,*nums in cases:
            x,z,plant,dec,f,lo,width=map(int,nums)
            if label!='empty': assert forward(plant,x,z)==dec
            start=lo>>f
            res=(dec^((x+z)<<4))&((1<<f)-1)
            n=((lo+width-1-res)>>f)-((lo-1-res)>>f)
            if n and (start<<f|res)<lo: start+=1
            native=launch('native',dec,x,z,lo>>5,width>>5)[1]
            assert label=='empty' or plant in native
            for m in ['wave1','auto']:
                hits=launch(m,dec,x,z,start,n)[1]
                assert hits==native,(label,x,z,dec,m,hits,native)
                w.writerow([label,x,z,plant,dec,f,lo,width,m,' '.join(map(str,hits))])

def squares():
    rng=random.Random(0x50802a)
    coords=[(5,7),(42,-18),(17,0),(0,17),(-135789,51233),(-512,1024),(5,256)]
    with open('logs/bounded-tiles.csv','w',buffering=1) as out:
        w=csv.writer(out);w.writerow('b x z plant target ordinal_start count method seeds'.split())
        for b in range(3,7):
            for i in range(15):
                x,z=coords[i%len(coords)]
                f=fixed(x,z)
                s=([1000,mask,0,(mask-gold)^silver,((1<<30)-gold)^silver,(1<<30)^silver] + [rng.getrandbits(64) for _ in range(9)])[i]
                s &= mask
                n=(1<<20)+i*127
                index=ranking(s,f,b)
                start=max(0,min(index-rng.randrange(n),2**(64-f)-n))
                dec=forward(s,x,z)
                ref=reference(dec,x,z,start,n,b)
                assert s in ref,(b,i,ref)
                for m in [f'compactTile{b}Reg',f'hiTile{b}Sm',f'hiTile{b}Hi']+([f'hiDiag{b}Reg16'] if b>=4 else []):
                    hits=launch(m,dec,x,z,start,n)[1]
                    assert hits==ref,(b,i,m,hits,ref)
                    w.writerow([b,x,z,s,dec,start,n,m,' '.join(map(str,hits))])

def sparse():
    rng=random.Random(0xdefaced)
    configs=[(b,name,x,z) for b,name,x,z in [
        (3,'hiFreePartial55Sparse3u8',5,7),(4,'hiFreePartial55Sparse4u8',5,7),
        (5,'hiFreePartial55Sparse5u32',5,7),(6,'hiFreePartial55Sparse6u32',42,-18),
        (7,'hiFreePartial55Ext7x256u8',5,7),(8,'hiFreePartial55Ext8x256u8',5,7),
        (6,'hiFreePartial55Sparse6u32',-512,1024),(6,'hiXSparse6',17,0),
        (6,'hiZSparse6',0,17),(6,'hiExactSparse6',-135789,51233),
        (5,'hiXSparse5',1048576,0),(5,'axTile5',5,256),(6,'axSparse6',5,256),(7,'hiFreePartial60Cap7u8',5,7)]]
    with open('logs/bounded-sparse.csv','w',buffering=1) as out:
        w=csv.writer(out);w.writerow('b x z source target planted ordinal_start count method seeds'.split())
        for b,m,x,z in configs:
            for i in range(10):
                u=rng.getrandbits(64)
                s=([1000,mask,0,((-gold-1)^silver)&mask,((1-gold)^silver)&mask,
                    ((1<<30)-1)^silver,((1<<30)^silver),u][min(i,7)])
                plant=i<9
                f=fixed(x,z);index=ranking(s,f,b);n=(1<<20)+i*73
                start=max(0,min(index-rng.randrange(n),2**(64-f)-n))
                d=forward(s,x,z)
                if not plant: d^=1<<40
                ref=reference(d,x,z,start,n,b);actual=launch(m,d,x,z,start,n)[1]
                assert actual==ref and (not plant or s in ref),(b,m,i,ref,actual)
                w.writerow([b,x,z,s,d,plant,start,n,m,' '.join(map(str,actual))])

def full():
    x,z=1<<20,0
    with open('logs/full.csv','w',buffering=1) as out:
        w=csv.writer(out);w.writerow('target x z candidates method ms count seeds'.split())
        import time
        for dec in [forward(1000,x,z),0,1,2,3,4,5]:
            t=time.perf_counter(); hits=reference(dec,x,z);dt=(time.perf_counter()-t)*1e3
            w.writerow([dec,x,z,1<<39,'original-compute_ab-wall',dt,len(hits),' '.join(map(str,hits))])
            assert all(forward(s,x,z)==dec for s in hits)
            for m in ['wave1','auto','hiXTile5','hiXSparse5']:
                dt,actual=launch(m,dec,x,z,0,1<<39)
                assert actual==hits,(m,dec,actual,hits)
                w.writerow([dec,x,z,1<<39,m,dt,len(hits),' '.join(map(str,hits))])
if __name__=='__main__':
    import sys
    for kind in sys.argv[1:] or ['numeric','squares','full']:
        {'numeric':numeric,'squares':squares,'sparse':sparse,'full':full}[kind]()
