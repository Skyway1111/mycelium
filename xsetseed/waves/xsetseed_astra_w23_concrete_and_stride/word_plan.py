"""Exact one-shot target means and logical table traffic for the fixed 64-way join."""
from fractions import Fraction as Q
import csv,json,subprocess
from structural import HERE,brute_edges,native_window
def main():
    certs=json.loads((HERE/'geometry.json').read_text())['cuts'];spec=[];meta=[]
    for c in certs:
        k=c['k'];m=c['modulus'];raw=1<<max(0,10-k)
        for resolution in (0,16,32):
            if k>=9 and resolution:continue
            B=c['bins'] if resolution==0 else [resolution]*3
            A=[];keep=[];rad=[]
            for z,b,r in zip(c['basis'],B,c['radii']):
                h=m//b;d=1 if resolution==0 else (r+h-1)//h
                # Dropping a universally accepting dimension preserves membership exactly.
                if resolution and 2*d+1>=b:b=1;d=0
                A.extend([z[0],b,d]);keep.append(b);rad.append(d)
            spec.append(' '.join(map(str,[k,*A])));meta.append((k,resolution,c,keep,rad,raw))
    (HERE/'word-input.txt').write_text(''.join(row.split(' ',1)[0]+' '+str(m[1])+' '+row.split(' ',1)[1]+'\n' for row,m in zip(spec,meta)))
    (HERE/'grid-input.txt').write_text('\n'.join(spec)+'\n')
    dest=HERE/'grid-counts.csv'
    with dest.open('w') as f:subprocess.run([str(HERE/'grid'),str(HERE/'grid-input.txt')],stdout=f,check=True)
    with (HERE/'work.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('k bins coherent_grid_neighbors raw_edges ordered_pair_den grid_num joint_num unary_builds cartesian_probes grid_entries joint_checks word_lookups bucket_updates prefix_visits stride_row_ors scratch_bytes logical_table_read_bytes logical_table_write_bytes units'.split())
        for (k,res,c,B,R,raw),record in zip(meta,csv.reader(dest.open()),strict=True):
            cut,neighbors,den,grid,joint,_=map(int,record);assert cut==k
            tiles=1<<(64-2*k);length=1<<k;stripes=length//64
            Qs=tiles*length*stripes;unary=2<<(64-k)
            dims=[b for b,r in zip(B,R) if min(b,2*r+1)<b]
            E=len(brute_edges(raw.bit_length()-1,*native_window(0,raw.bit_length()-1))) if raw>1 else 1
            use=E<raw*raw
            lookups=Qs*(len(dims)+int(use));updates=tiles*length*(len(dims)+int(use))
            # Implement a constant-cost sliding XOR across disjoint singleton-bin bitmaps.
            # Each active axis clears B words, bins the left stripe, then rolls over B bins.
            # Raw rows are built once per stripe from disjoint low-symbol membership bitmaps.
            active=[(b,r) for b,r in zip(B,R) if min(b,2*r+1)<b]
            runs=tiles*stripes
            places=runs*sum(b for b,_ in active)
            initial=runs*sum(2*r+1 for b,r in active)
            rawinit=runs*raw if use else 0
            rawors=runs*E if use else 0
            read_words=updates+initial+2*places+rawors+lookups
            write_words=updates+2*places+2*rawinit
            scratch=8*(sum(dims)+max([0,*dims])+2*raw*int(use))
            ver=Q((1<<64)*joint,den);entries=Q((1<<64)*grid,den)
            units=unary+lookups+updates+initial+3*places+2*rawinit+rawors+ver
            w.writerow([k,res,neighbors,E,den,grid,joint,unary,(1<<(64-k))*neighbors,entries,ver,lookups,updates,places,rawors,scratch,8*read_words,8*write_words,units])
if __name__=='__main__':main()
