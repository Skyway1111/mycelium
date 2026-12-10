"""Final four-way, first-order counterbalanced official race."""
import csv
import itertools
from bench import forward,launch
from finalbench import n
tile='hiFreePartial60Cap7u8'
def main():
    methods=['native','wave1','auto',tile]
    orders=[[0,1,3,2],[1,2,0,3],[2,3,1,0],[3,0,2,1]]
    starts=[0,0x1234567800000000>>5,(1<<59)-n,0xcd7825c000000000>>5,
            0x8f16e84000000000>>5,0x51759bc000000000>>5]
    with open('logs/headtohead.csv','w',buffering=1) as out:
        w=csv.writer(out); w.writerow('rep x z method first candidates ms checked_Gs seeds'.split())
        for r in range(12):
            for i in orders[r%4]:
                m=methods[i]; start=starts[r%6]; d=5504131388542975368
                dt,hits=launch(m,d,5,7,start,n)
                assert (start!=0 or 1000 in hits) and all(forward(s,5,7)==d for s in hits)
                w.writerow([r,5,7,m,start,n,dt,n/dt/1e6,' '.join(map(str,hits))])
        d=forward(1000,5,256)
        for r,order in enumerate(itertools.permutations(['wave1','native','axSparse6'])):
            for m in order:
                start=starts[r];dt,hits=launch(m,d,5,256,start,n)
                assert (start!=0 or 1000 in hits) and all(forward(s,5,256)==d for s in hits)
                w.writerow([r,5,256,m,start,n,dt,n/dt/1e6,' '.join(map(str,hits))])
if __name__=='__main__':main()
