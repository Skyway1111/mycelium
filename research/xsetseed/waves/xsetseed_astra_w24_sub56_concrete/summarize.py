"""Summarize exact fractions and like-for-like CUDA event pairs."""
import csv
import statistics as st
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

HERE=Path(__file__).resolve().parent
def rows(name):return list(csv.DictReader((HERE/name).open()))
def fraction(row,k,d):return Fraction(int(row[k]),int(row[d]))
def paired(name):
    log=rows(name);result=defaultdict(list)
    for i in range(0,len(log),2):
        p,c=sorted(log[i:i+2],key=lambda r:r['method']!='P6635')
        assert p['method']=='P6635' and c['method']!='P6635' and p['seed']==c['seed'] and p['rep']==c['rep'] and p['bits']==c['bits']
        result[c['method']].append((p,c))
    return result
def median(pairs,which,key):return st.median(float(p[which][key]) for p in pairs)
def main():
    feats=rows('features.csv');tor=rows('torus.csv');pal=rows('palettes.csv')
    with (HERE/'best.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['k','filter','parameter','bits_or_variants','numerator','denominator'])
        for k in range(7,11):
            def emit(key,detail,n,frac):w.writerow([k,key,detail,n,frac.numerator,frac.denominator])
            a=next(r for r in pal if int(r['k'])==k and r['palette']=='512' and r['envelope']=='signed')
            emit('wrapped+physical stride','axes',512,fraction(a,'pass_stride','denominator'))
            for D in (256,512):
                best=min((r for r in feats if int(r['k'])==k and int(r['D'])==D),key=lambda r:fraction(r,'pass','denominator'))
                emit('strict binary',f"lift {best['lift']} bins "+'/'.join(best['b'+str(i)] for i in range(3)),D,fraction(best,'pass','denominator'))
            for e in sorted({4,k-3}):
                b=next(r for r in tor if int(r['k'])==k and int(r['lift'])==e and r['bins']=='64' and r['slabs']=='4')
                emit('3D torus',f'lift {e}',2**(e-1),fraction(b,'pass_3d_masked','denominator_masked'))
    with (HERE/'gpu-summary.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow('method bits pairs regs local_bytes baseline_Tps candidate_Tps candidate_days median_paired_speedup wins'.split())
        for bits in (38,40):
            for method,pairs in paired(f'gpu-paired{bits}.csv').items():
                speeds=[float(b['trillion_per_s'])/float(a['trillion_per_s']) for a,b in pairs];rate=median(pairs,1,'trillion_per_s')
                w.writerow([method,bits,len(pairs),pairs[0][1]['registers'],pairs[0][1]['local_bytes'],median(pairs,0,'trillion_per_s'),rate,2**64/(rate*1e12*86400),st.median(speeds),sum(v>1 for v in speeds)])
if __name__=='__main__':main()
