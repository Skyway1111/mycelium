"""Exhaustive projected marker motifs on the requested periodic carry graphs."""
from itertools import product
from functools import cache
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent/'xsetseed_astra_w19_rectjoin'))
from markers import transitions


PAIRS=[('001','010'),('0001','0010')]+list(product(('01','10'),('001','010','100','011','101','110')))


@cache
def column(s,t,marker):
    tr=transitions(s,t)
    symbols=(0,1) if marker==2 else (marker,)
    return tuple(tuple(merge(tr[q][2*x+y] for x in symbols)
                       for y in (0,1)) for q in range(16))


def merge(values):
    ans=0
    for mask in values:
        ans|=mask
    return ans


def neighborhood(lane1,lane2,motif,length):
    counts={15:1}
    for i in range(length):
        table=column(lane1[i%len(lane1)],lane2[i%len(lane2)],motif[i%len(motif)])
        nxt={}
        for q,v in counts.items():
            for dest in table[q]:
                if dest:nxt[dest]=nxt.get(dest,0)+v
        counts=nxt
    return sum(counts.values())


def audit(first,second,width=36):
    from math import lcm
    s=tuple(map(int,first));t=tuple(map(int,second))
    period=lcm(len(s),len(t))
    best=None;tests=hits=0
    for motif in product(range(3),repeat=period):
        k=0
        counts={15:1}
        for i in range(width):
            symbol=motif[i%period]
            k+=symbol!=2
            table=column(s[i%len(s)],t[i%len(t)],symbol)
            nxt={}
            for state,mass in counts.items():
                for dest in table[state]:
                    if dest:nxt[dest]=nxt.get(dest,0)+mass
            counts=nxt
            if not k:continue
            L=i+1;degree=sum(counts.values())
            num,den=degree**5,1<<(5*L-3*k)
            tests+=1;hits+=num<den
            if best is None or num*best[1]<den*best[0]:
                best=(num,den,L,k,degree,''.join('01*'[v] for v in motif))
    return tests,hits,best


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--width',type=int,default=48)
    args=p.parse_args()
    print('left,right,tests,hits,min_ratio,length,fixed,neighbors,motif')
    for a,b in PAIRS:
        num,hits,(u,v,L,k,D,pat)=audit(a,b,args.width)
        print(a,b,num,hits,format(u/v,'.9f'),L,k,D,pat,sep=',',flush=True)
