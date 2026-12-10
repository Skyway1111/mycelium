"""Exact size obstruction to arbitrary bijective Fibonacci relabelings."""
from math import lcm,log2
from periodic import PAIRS,transitions


def count(a,b,start,width):
    mass={15:1}
    for i in range(start,start+width):
        table=transitions(int(a[i%len(a)]),int(b[i%len(b)]))
        nxt={}
        for q,num in mass.items():
            for v in table[q]:
                if v:nxt[v]=nxt.get(v,0)+num
        mass=nxt
    return sum(mass.values())


if __name__=='__main__':
    print('left,right,width,max_all_entry_pairs,log2_per_column,strict_size_obstruction')
    for a,b in PAIRS:
        P=lcm(len(a),len(b))
        for B in range(P,121,P):
            C=max(count(a,b,j,B) for j in range(P))
            strict=C*250**B<809**B
            if strict:break
        print(a,b,B,C,f'{log2(C)/B:.9f}',int(strict),sep=',')
