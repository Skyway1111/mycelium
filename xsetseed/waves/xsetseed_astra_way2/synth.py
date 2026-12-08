"""Recompute the emitted full basis, probability bounds and tabular benchmark extracts."""
import math
from design import *
def derive():
    ws=sorted((int(l,16)|(int(h,16)<<64) for h,l in map(str.split,(ROOT/'exact21.txt').read_text().splitlines())),key=lambda z:(z.bit_count(),z))
    out=[]
    for w in ws:
        if len(basis(out+[w]))>len(out):out.append(w)
        if len(out)==64:break
    (ROOT/'light_basis64.json').write_text(json.dumps(list(map(hex,out)),indent=2)+'\n')
    prob={}
    for k in REPORT_K:
        p=math.prod((2**64-2**i)/(2**128-2**i) for i in range(k));g=math.prod(2**k-2**i for i in range(k));val=0
        for s in range(1,100):
            old=val;val+=math.comb(128,s)*(2**k-1)**s/g*p
            if val>.01:prob[k]=dict(lower=s,prob_below=old);break
    (ROOT/'probabilities.json').write_text(json.dumps(prob,indent=2)+'\n')
    import csv
    with (ROOT/'enumeration.csv').open('w') as f:
        w=csv.writer(f);w.writerow('n,kind,k,method,visits,preleaf_probes,solutions,checksum_sum,checksum_xor,seconds,visits_per_solution,ns_per_solution'.split(','))
        for n in (12,16,20,24,64):
            fname=(f'extended{n}.txt' if n in (24,64) else f'enum{n}.txt')
            for line in (ROOT/fname).read_text().splitlines():
                row=line.split();sol=int(row[6]);w.writerow(row+[int(row[4])/sol if sol else '',float(row[-1])*1e9/sol if sol else ''])
if __name__=='__main__':derive()
