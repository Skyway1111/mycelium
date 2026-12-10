"""Exact limb transcripts and interaction ranks on the physical production saddle cubes."""
import argparse
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'xsetseed_astra_w13_fullcube'))
from cubes import K1,K2,anf,parameters,physical,reverse,shift


def truth(n,family):
    a,b,g=parameters(n,family)
    d=round(n*(1-1/(2*2**(113/128)-1))/2)
    base,free,trace=physical(n,family,d)
    mask=(1 << n)-1
    ids=np.arange(1 << d,dtype=np.uint64)
    raw=np.full_like(ids,base)
    for j,i in enumerate(i for i in range(n) if free >> i & 1):
        raw|=((ids >> j)&1) << i
    high=(raw+g)&mask
    assert not (free & (free >> a)) and np.all((raw ^ high)==(trace ^ mask))
    middle=[(K1*shift(word,a))&mask for word in (raw,high)]
    post=[shift(y,b) for y in middle]
    output=[K2*w & mask for w in post]
    return d,ids,middle,post,output


def process(parts,total,n,k,ids,weight,details):
    cuts=[j*n//k for j in range(k+1)]
    mask=(1 << n)-1
    assert np.array_equal(sum(parts)&mask,total)
    carries=[]
    packed=np.zeros_like(ids)
    width=(k-1).bit_length()
    for i,t in enumerate(cuts[1:-1]):
        low=(1 << t)-1
        carry=sum(v & low for v in parts) >> t
        assert int(carry.max())<k
        carries.append(carry)
        packed |= carry << (width*i)
    if not details:
        return carries,None,None
    coef=anf(packed)
    degrees=[]
    for i in range(k-1):
        here=[]
        for j in range(width):
            nonzero=weight[(coef & (1 << (width*i+j)))!=0]
            here.append(str(int(nonzero.max())) if len(nonzero) else '-')
        degrees.append('/'.join(here))
    tail=[0]*(k-1)
    for start,delta in enumerate(carries,1):
        for i in range(start,k):
            tail[i-start]+=int(np.count_nonzero(delta))
            if i+1<k:
                limb=(1 << (cuts[i+1]-cuts[i]))-1
                digit=(total >> cuts[i]) & limb
                delta=(delta+limb-digit) >> (cuts[i+1]-cuts[i])
    return carries,'.'.join(degrees),'/'.join(map(str,tail))


def profiles(n,family,queries=False):
    d,ids,middle,post,output=truth(n,family)
    weight=np.bitwise_count(ids)
    mask=(1 << n)-1
    for k in (4,7):
        joint=np.zeros_like(ids)
        separate=[]
        fields=[]
        linear=[]
        for y,w,x in zip(middle,post,output):
            yparts=[]
            xparts=[]
            for i in range(k):
                v=((1 << ((i+1)*d//k))-(1 << (i*d//k)))
                yparts.append((y[ids & v]-(y[0] if i else np.uint64(0))) & mask)
                limb=(1 << ((i+1)*n//k))-(1 << (i*n//k))
                xparts.append((K2*(w & limb)) & mask)
            if queries:
                middle_linear=np.bitwise_xor.reduce(yparts)
                shifted=shift(middle_linear,parameters(n,family)[1])
                key=np.zeros_like(ids)
                for bit in range(n):
                    if K2 >> bit & 1:
                        key ^= shifted << bit
                linear.append(key & mask)
            for vec,total,rads in [(yparts,y,[k]*(k-1)),(xparts,x,list(range(1,k)))]:
                carries,degrees,tail=process(vec,total,n,k,ids,weight,not queries)
                local=np.zeros_like(ids)
                for digit,radix in zip(carries,rads):
                    assert int(digit.max())<radix
                    joint=joint*radix+digit
                    local=local*radix+digit
                separate.append(len(np.unique(local)))
                fields += [degrees,tail]
        if queries:
            _,labels,counts=np.unique(joint,return_inverse=True,return_counts=True)
            syn=output[0] ^ reverse(output[1],n)
            correction=syn ^ linear[0] ^ reverse(linear[1],n)
            for r in sorted(set([0,*range(4,min(d,n)+1,4),d,n])):
                proj=syn & ((1 << r)-1)
                order=np.lexsort((proj,labels))
                lab=labels[order]
                val=proj[order]
                changed=np.r_[True,(lab[1:]!=lab[:-1])|(val[1:]!=val[:-1])]
                distinct=np.bincount(lab[changed],minlength=len(counts))
                palette=len(np.unique(correction & ((1 << r)-1)))
                yield [n,family,d,k,r,len(counts),int(distinct.sum()),int(distinct @ counts),palette]
            continue
        _,counts=np.unique(joint,return_counts=True)
        collision=int(counts @ counts)
        yield [n,family,d,k,*separate,len(counts),int(counts.max()),collision,*fields]


def ranks(n,family):
    d,_,_,_,output=truth(n,family)
    coefs=anf(output[0] ^ reverse(output[1],n)).astype('<u8',copy=False).tobytes()
    for q in sorted(set([max(1,d-math.ceil(math.log2(n))-1),max(1,d-math.ceil(math.log2(n)))])):
        p=subprocess.run([str(HERE/'.interactions'),*map(str,(n,d,q))],input=coefs,capture_output=True,check=True)
        hist=p.stdout.decode().strip()
        assert sum(int(pair.split('=')[1]) for pair in hist.split())==math.comb(d,q)
        yield [n,family,d,q,hist]


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('job',choices=['build','carries','rank','queries'])
    p.add_argument('n',nargs='*',type=int)
    args=p.parse_args()
    if args.job=='build':
        subprocess.run(['g++','-O3','-std=c++20','-march=native',str(HERE/'interactions.cpp'),'-o',str(HERE/'.interactions')],check=True,env={**os.environ,'TMPDIR':str(HERE)})
    else:
        if args.job=='rank':
            print('n,stride,d,subset_size,rank_histogram')
        elif args.job=='queries':
            print('n,stride,d,lists,projected_bits,transcripts,nonempty_cells_numerator,scanned_vertices_numerator,carry_correction_palette')
        else:
            suffix=','.join(f'{label}_{stat}' for label in ('yL','xL','yH','xH') for stat in ('degree','chain_tail'))
            print('n,stride,d,lists,yL_labels,xL_labels,yH_labels,xH_labels,joint_labels,max_fiber,collision_numerator,'+suffix)
        for n in args.n or [*range(12,25),64]:
            for family in ('prod','alt'):
                for row in (ranks(n,family) if args.job=='rank' else profiles(n,family,args.job=='queries')):
                    print(*row,sep=',',flush=True)
