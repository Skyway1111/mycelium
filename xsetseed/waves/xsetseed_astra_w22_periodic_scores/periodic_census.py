"""Enumerate all periodic origins modulo the proved affine relabelings."""
from argparse import ArgumentParser
from itertools import product
from math import lcm
from pathlib import Path
import csv
import numpy as np
from graph import canonical,digit
from periodic_proof import HERE,weak,strong

FAMILIES=[('001','010'),('0001','0010')]+list(product(('01','10'),('001','010','100','011','101','110')))
def groups(L):
    out={}
    for a,b in FAMILIES:
        for i in range(lcm(len(a),len(b))):
            aa=a[i%len(a):]+a[:i%len(a)];bb=b[i%len(b):]+b[:i%len(b)];key=canonical(L,digit(a,L,i),digit(b,L,i))[:2];out.setdefault(key,(aa,bb,[]))[2].append((a,b,i))
    return out

if __name__=='__main__':
    p=ArgumentParser();p.add_argument('L',type=int);p.add_argument('--make',action='store_true');p.add_argument('--output',default='periodic-duals.csv');p.add_argument('--expect',type=int);args=p.parse_args()
    total=0
    with open(args.output,'w') as f:
        out=csv.writer(f,lineterminator='\n');out.writerow(['L','s','t','first','second','origins','kind','scale','remaining_size_tests']);f.flush()
        for (s,t),(a,b,events) in groups(args.L).items():
            L=args.L
            if (HERE/f'kernel-{L}-{a}-{b}.npz').exists():_,_,_,_,d,_=strong(L,a,b);kind='strong';missing=0
            else:
                existing=HERE/f'weak-{L}-{a}-{b}.npz'
                if args.make and not existing.exists():
                    from weak_search import find
                    find(L,a,b);res=weak(L,a,b,True)
                elif existing.exists():res=weak(L,a,b)
                else:continue
                _,_,_,_,d,missing,_=res;assert missing==0;kind='rectangle'
            other=HERE/'zero-laws'/f'{L}-{s}-{t}.npz'
            if other.exists():
                from zero_census import check
                with np.load(other) as v:check(L,s,t,v)
                if kind=='rectangle':kind='strong+rectangle'
            out.writerow([L,s,t,a,b,len(events),kind,d,missing]);f.flush();total+=len(events)
    if args.expect is not None:assert total==args.expect,(total,args.expect)
