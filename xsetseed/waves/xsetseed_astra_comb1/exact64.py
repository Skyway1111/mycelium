import csv
from collections import defaultdict
from fullwidth import allfiles,read,write

groups=defaultdict(list)
for r in allfiles('slices'):
    groups[int(r['m']),int(r['b'])].append(r)
N=2**64;out=[]
for (m,b),rs in sorted(groups.items()):
    assert len({r['anchor'] for r in rs})==len(rs)==48
    k=32+b;T=sum(int(r['seeds']) for r in rs)
    row=dict(m=m,b=b,sections=len(rs),seeds_in_sections=T)
    for metric in ('physical','visited','survive'):
        cnt=sum(int(r[metric]) for r in rs)
        f=metric
        low=max(1,cnt);high=cnt+N-T
        if metric=='physical' or b==0 or (b==1 and metric=='visited'):
            low=max(low,2**k,cnt+2**k-len(rs)*2**b)
            if k==64:low=high=N
        row[f+'_lower']=low;row[f+'_upper']=high
    out.append(row)
write('partial64_exact_bounds.csv',out)
out=[]
for k in range(65):
    d=min(64,57+k);r=max(0,2*k-64);rprev=max(0,2*(k-1)-64)
    for m in (0,8,12,16,20):
        out.append(dict(k=k,m=m,classes=2**m,physical=2**d,expected_visited=2**(d-rprev),expected_survive=2**(d-r),
                        exact_visited_for_all_targets=(2**(d-rprev) if rprev==0 else ''),
                        exact_survive_for_all_targets=(2**(d-r) if r==0 else '')))
write('carry64.csv',out)

