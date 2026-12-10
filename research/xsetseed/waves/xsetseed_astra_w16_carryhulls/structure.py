"""Native transcript prices, enumerated differences and ordered communication widths."""
import argparse
from itertools import combinations
from pathlib import Path
import subprocess
import sys
from random import Random

sys.dont_write_bytecode=True
import numpy as np
from solvers import band, invshift, mix, pos, shifts
from audit import K1,K2,domain,forward

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'xsetseed_astra_w15_condcube'))
from condition import data
from cubes import physical, parameters


def f2rank(words):
    piv={}
    for x in words:
        while x:
            i=x.bit_length()-1
            if i not in piv:
                piv[i]=x
                break
            x^=piv[i]
    return len(piv)


def native(n, kind, p):
    d,ids,labels,trace=data(n,kind,p)
    order=np.argsort(trace,kind='stable')
    sizes=np.diff(np.r_[0,np.flatnonzero(np.diff(trace[order]))+1,len(ids)])
    payload=sizes.astype('<u4').tobytes()+ids[order].astype('<u4').tobytes()
    degree=4 if p==4 else 1
    out=subprocess.check_output([str(HERE/'.ranks'),str(d),str(degree),str(len(sizes))],input=payload)
    Q,weighted,defective=map(int,out.decode().split(','))
    if n<25:
        # Independent dual row calculation, with every monomial constructed directly.
        mm=[sum(1<<j for j in idx) for k in range(degree+1) for idx in combinations(range(d),k)]
        features=[sum(1<<i for i,v in enumerate(mm) if j&v==v) for j in range(1<<d)]
        off=0
        qr=0
        for s in sizes:
            qr+=f2rank(features[int(j)] for j in ids[order[off:off+s]])
            off+=s
        assert Q==qr
    # Explicit target inversion after full construction, with exact table lookups.
    perm=np.argsort(labels,kind='stable')
    keys=labels[perm]
    rng=Random(n+len(sizes))
    target_list=[int(labels[rng.randrange(len(labels))]) for _ in range(4)]+[rng.getrandbits(n) for _ in range(4)]
    for t in target_list:
        a,b=np.searchsorted(keys,np.uint64(t),side='left'),np.searchsorted(keys,np.uint64(t),side='right')
        assert set(map(int,trace[perm[a:b]]))==set(map(int,trace[labels==t]))
    return d,len(sizes),Q,weighted,defective,len(set(map(int,labels)))


def prod(n,kind):
    a,b,g=parameters(n,kind)
    d=round(n*(1-1/(2*2**(113/128)-1))/2)
    base,free,_=physical(n,kind,d)
    mask=(1<<n)-1
    diffs=[]
    proj=[]
    for u in domain(base,free):
        left=forward(u,n,K1&mask,K2&mask)[0]
        right=forward(u+np.uint64(g),n,K1&mask,K2&mask)[0]
        diffs.append((right-left)&np.uint64(mask))
        # Input IDs split by position; exact one-way width of this single output bit.
        from cubes import reverse
        proj.append(((left^reverse(right,n))>>(n-1))&1)
    vals=np.concatenate(diffs)
    low=d//2
    mat=np.concatenate(proj).reshape(-1,1<<low).T
    packed=np.packbits(mat,axis=1,bitorder='little')
    rows=[int.from_bytes(bytes(row),'little') for row in packed]
    return d,len(np.unique(vals)),len(set(rows)),f2rank(rows)


def spread(n):
    a,b=shifts(n);L=n-a-b
    d=min(b-1,max(1,round(n*(1-1/(2*2**(113/128)-1))/2)))
    h=b-d
    q=(1<<h)-1
    rr=d+1
    if rr+b>n: raise ValueError('precision')
    rng=Random(n);k1=q+(rng.getrandbits(n-b-rr)<<(b+rr));k2=rng.getrandbits(n)|1
    G=(1<<n)-(1<<d)
    lowmask=(1<<rr)-1
    residues=set()
    for arr in domain(0,(1<<d)-1):
        x=forward(arr,n,k1,k2)[0]
        y=forward(arr+np.uint64(G),n,k1,k2)[0]
        residues.update(map(int,np.unique((y-x)&np.uint64(lowmask))))
    pred=min(L,d)+((q-1) % (1<<max(0,d-L))).bit_count()
    assert len(residues)==1<<pred
    return d,h,pred


def bp(t,k,enumerate_rows):
    n=64*t
    s=10*t
    B=1<<k
    assert 2*k<=17*t
    a,b=shifts(n)
    G=invshift(invshift(1<<(n-1),b,n),a,n)
    assert not G&band(s,s+2*k)
    ell=((B//3)|1) if k>1 else 1
    K=(B-1)*B+ell
    expected=B-ell+1
    xs=range(B) if enumerate_rows else [0,1,B//3,B-1]
    rng=Random(n+k)
    mask=(1<<n)-1
    for kk in [K, K+(rng.getrandbits(max(0,n//2-2*k))<<(2*k)),
               K+(rng.getrandbits(n-2*k)<<(2*k))]:
        for x in xs:
            f=(kk*x//B)%B
            assert f==(-x+ell*x//B)%B
            for y in ([0,1,B//2,B-1] if enumerate_rows else [rng.randrange(B) for _ in range(12)]):
                u=(x+B*y)<<s
                xl=mix(u,n,1,kk)
                xr=mix(u+G,n,1,kk)
                assert xl^xr==1<<(n-1)
                j=s+2*k-1
                assert ((xl>>j)&1)==int((f+ell*y)%B>=B//2)
        if enumerate_rows:
            seg=(1<<(B//2))-1
            # Reorder the suffix by ell*y. The rows are cyclic shifts of the half-circle.
            rows=[]
            mm=(1<<B)-1
            for x in xs:
                f=(kk*x//B)%B
                ss=(B//2-f)%B
                rows.append(((seg<<ss)|(seg>>(B-ss)))&mm)
            assert len(set(rows))==expected
            assert f2rank(rows)==min(expected,B//2+1)
    return n,k,ell,expected,min(expected,B//2+1)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('job',choices=['transcript','native','spread','width'])
    ap.add_argument('width',nargs='*',type=int);args=ap.parse_args()
    if args.job=='transcript':
        print('n,stride,lists,d,fibers,query_rank,weighted_rank,rank_deficient,syndromes')
        for n in args.width or [*range(12,25),64]:
            for kind in ('prod','alt'):
                for p in (4,7):
                    print(n,kind,p,*native(n,kind,p),sep=',',flush=True)
    elif args.job=='native':
        print('n,stride,d,distinct_D,ordered_width,GF2_rank')
        for n in args.width or [*range(12,25),64]:
            for kind in ('prod','alt'):
                print(n,kind,*prod(n,kind),sep=',',flush=True)
    elif args.job=='spread':
        print('n,d,low_height,log_distinct_projected_D')
        for n in args.width or [*range(12,25),64]:
            print(n,*spread(n),sep=',',flush=True)
    else:
        print('n,k,low_digit,exact_width,field_rank')
        for k in range(1,9):
            print(*bp(1,k,True),sep=',')
        for t in (2,4,8,16,32):
            print(*bp(t,8*t,False),sep=',')
