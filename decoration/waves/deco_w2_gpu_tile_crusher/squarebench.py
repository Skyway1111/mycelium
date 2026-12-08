import csv
import itertools
from bench import fixed,forward,launch
from finalbench import cases,n
entries=[
 ('hiFreePartial55Ext7x256u8',7),
 ('hiXSparse6',6),('hiZSparse6',6),('hiFreePartial55Sparse6u32',6),
 ('hiFreePartial55Sparse6u32',6),('hiExactSparse6',6),('hiFreePartial55Sparse6u32',6)]
def main():
 with open('logs/compensated-paired.csv','w',buffering=1) as f:
    w=csv.writer(f);w.writerow('rep x z method b first candidates ms checked_Gs seeds'.split())
    for rep in range(6):
      for i,(x,z) in enumerate(cases+[(1048576,0)]):
        chosen,b=(entries+ [('hiXSparse5',5)])[i]
        d=forward(1000,x,z)
        for m in list(itertools.permutations(['native','wave1',chosen]))[(rep+i)%6]:
            bits=5 if m=='native' else fixed(x,z)
            s=[0,(1<<(64-bits))-n,0x1234567800000000>>bits,0x75f211c000000000>>bits,0x920cb60000000000>>bits,0xc30eb00000000000>>bits][rep]
            dt,hits=launch(m,d,x,z,s,n)
            if s==0: assert 1000 in hits
            assert all(forward(seed,x,z)==d for seed in hits)
            w.writerow([rep,x,z,m,b if m==chosen else '',s,n,dt,n/dt/1e6,' '.join(map(str,hits))])
if __name__=='__main__':main()
