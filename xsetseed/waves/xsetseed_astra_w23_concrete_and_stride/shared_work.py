"""Whole-target exact accounting for each shared dimension, including the scalar/bitset switch."""
import csv
from fractions import Fraction as Q
from structural import HERE

def rows():
    specs={}
    for line in (HERE/'word-input.txt').read_text().splitlines():
        k,v,*s=map(int,line.split());specs[k,v]=[s[i:i+3] for i in (0,3,6) if 2*s[i+2]+1<s[i+1]]
    for row in csv.DictReader((HERE/'work.csv').open()):
        k,v=map(int,(row['k'],row['bins']));axes=specs[k,v];f=1<<max(0,10-k);edges=int(row['raw_edges']);use=edges<f*f;m=len(axes)+use
        ver=Q(row['joint_checks']);grid=Q(row['grid_entries'])
        for c in range(k+1):
            tiles=1<<(64-2*k+c);n=1<<(k-c);s=(n+63)//64;runs=tiles*s;posts=2*tiles*n
            queries=runs*n*m;updates=tiles*n*m;places=runs*sum(b for _,b,_ in axes)
            first=runs*sum(2*r+1 for _,_,r in axes);rawinit=runs*f*use;ors=runs*edges*use
            bit=queries+updates+first+3*places+2*rawinit+ors;scalar=tiles*n*n*m
            direct=scalar<bit;read=8*(updates+first+2*places+ors+queries);write=8*(updates+2*places+2*rawinit)
            yield dict(k=k,bins=v,shared=c,mode='scalar' if direct else 'bitset',tiles=tiles,private_list=n,
                 grid_pairs=grid/(1<<c),joint_checks=ver,unary_builds=posts,word_lookups=0 if direct else queries,
                 bucket_updates=0 if direct else updates,scalar_predicates=scalar if direct else 0,
                 logical_table_read_bytes=0 if direct else read,logical_table_write_bytes=0 if direct else write,
                 scalar_raw_mask_bytes=4*tiles*n*n*use if direct else 0,units=posts+min(bit,scalar)+ver)
if __name__=='__main__':
    data=list(rows());p=HERE/'shared-work.csv'
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n');w.writeheader();w.writerows(data)
