"""Verify physical communication matrices, mirror-box incidences and batching constants."""
import argparse
from itertools import product
from math import comb, cos, log2, pi
from random import Random

import numpy as np

from modular import Cube


def modrank(matrix,p):
    a=matrix.astype(np.int64)
    rank=0
    for col in range(a.shape[1]):
        rows=np.flatnonzero(a[rank:,col])
        if not len(rows):
            continue
        pivot=rank+rows[0]
        a[[rank,pivot]]=a[[pivot,rank]]
        a[rank] = a[rank]*pow(int(a[rank,col]),-1,p)%p
        a[rank+1:] = (a[rank+1:] - a[rank+1:,col,None]*a[rank])%p
        rank+=1
    return rank


def table(n,perturb=False,which=0):
    g=Cube(n,True,perturb)
    c=g.c
    weights=[(-2*(1 << i))%15 for i in range(c)]
    rows=[]
    cols=[]
    assert g.b-g.start>=8
    for x,s in product(range(1 << c),range(15)):
        dx=((s-x)*pow(1 << g.start,-1,15))%15
        dy=((-s-(1+(1 << g.b))*x)*pow(1 << (g.start+4),-1,15))%15
        rows.append(x|(dx << g.start))
        cols.append((x << g.b)|(dy << (g.start+4)))
    actual=np.zeros((len(rows),len(cols)),dtype=np.int8)
    phase_mask=(1 << g.e)-1
    t=[g.syndrome(0),g.syndrome(g.free),16][which]
    labels={(raw&phase_mask,(raw >> g.b)&phase_mask):values for raw,_,values in g.phases(0)}
    exponents=np.full((1 << g.e,1 << g.e),-1,dtype=int)
    for (x,y),values in labels.items():
        if t in values:
            exponents[x,y]=(-2*(x&y)-values[t])%15
    for i,l in enumerate(rows):
        for j,r in enumerate(cols):
            val=g.syndrome(l|r)==t
            x,y=i//15,j//15
            z=exponents[x&phase_mask,y&phase_mask]
            assert val==(z>=0 and (i%15-j%15+z-2*(x&y&~phase_mask))%15==0)
            actual[i,j]=val
    ranks=[]
    for p in (2,3,5,7,17):
        v=p if p in (3,5) else 1
        # Expand the phase matrix over the 15-dimensional regular representation.
        local=np.zeros((15*(1 << g.e),15*(1 << g.e)),dtype=int)
        for (x,y),z in np.ndenumerate(exponents):
            if z>=0:
                for label in range(15):
                    local[15*x+label,15*y+(label+z)%15]=1
        local_ranks=[]
        for j in range(min(c-g.e,v)+1):
            local_ranks.append(modrank(local,p))
            block=local.reshape(-1,15,len(local))
            local=(np.roll(block,-1,axis=1)-block).reshape(local.shape)%p
        pred=sum(comb(c-g.e,j)*local_ranks[min(j,v)] for j in range(c-g.e+1))
        assert modrank(actual,p)==pred
        ranks.append(pred)
    spectrum=[]
    for k in range(15):
        char=np.where(exponents<0,0,np.exp(2j*pi*k*exponents/15))
        prod_sq=list(np.linalg.svd(char,compute_uv=False)**2)
        for w in weights[g.e:]:
            h=2*abs(cos(pi*((k*w)%15)/15))
            prod_sq=[v*(2+sign*h) for v in prod_sq for sign in (-1,1)]
        spectrum.extend(prod_sq)
    expected=np.sort(spectrum)[::-1]
    observed=np.linalg.svd(actual.astype(float),compute_uv=False)**2
    np.testing.assert_allclose(observed,expected,atol=1e-7,rtol=1e-10)
    cumulative=np.cumsum(expected)
    ranks99=int(np.searchsorted(cumulative,.99*cumulative[-1]))+1 if cumulative[-1]>1e-10 else 0
    return [n,c,g.e,which,t,len(rows),len(rows)**2,*ranks,ranks99]


def mirror(n):
    rng=Random(14556+n)
    N=1 << n
    mask=N-1
    h=n//2
    b=(27*n+32)//64
    qs=range((1 << (h-1))+1,1 << h,2) if n<=14 else sorted(set((1 << (h-1))|rng.getrandbits(h-1)|1 for _ in range(5)))
    k=max(1,min(h-1,round(.16*n)))
    l=max(1,round(.12*n))
    shifts=set([0,min(b-l,n-h-l)])
    comparisons=vertices=0
    for q in qs:
        j=pow(q,-1,N)
        for s in sorted(shifts):
            xb=((1 << k)-1) << s
            wb=((1 << l)-1) << s
            if n<=14:
                x0=np.array([i for i in range(N) if not i&xb],dtype=np.uint64)
                w0=np.array([i for i in range(N) if not i&wb],dtype=np.uint64)
            else:
                x0=np.array([rng.getrandbits(n)&~xb for _ in range(128)],dtype=np.uint64)
                w0=np.array([rng.getrandbits(n)&~wb for _ in range(128)],dtype=np.uint64)
            w=w0[:,None] | (np.arange(1 << l,dtype=np.uint64) << s)
            x=x0[:,None] | (np.arange(1 << k,dtype=np.uint64) << s)
            forward=((w*q)&mask) & (mask ^ xb)
            mid=(x*j)&mask
            step=b
            while step<n:
                mid ^= mid >> step
                step*=2
            inverse=mid & (mask ^ wb)
            for result in (forward,inverse):
                ordered=np.sort(result,axis=1)
                assert np.all(ordered[:,1:]!=ordered[:,:-1])
                comparisons+=len(result)
                vertices+=result.size
    return [n,h,k,l,len(qs),comparisons,vertices]


def batch():
    def ent(x):
        return -x*log2(x)-(1-x)*log2(1-x)
    lo,hi=0,.5
    for _ in range(60):
        v=(lo+hi)/2
        if ent(v)>1-v: hi=v
        else: lo=v
    print(f'floor={1-hi:.12f}')
    for t in (.555,.638,.6380702574):
        print(f'theta={t:.10f}, monomial_exponent={ent(1-t):.12f}')
    # Enumerate all F2 degree-j polynomials at d=3. Grouping by whether the
    # origin is correct gives the two endpoints of the sharp error tradeoff.
    for d in (2,3):
        H=1 << d
        for j in range(d+1):
            mon=[sum(1 << x for x in range(H) if x&m==m)
                 for m in range(H) if m.bit_count()<=j]
            tab=[0]
            for a in mon:
                tab += [v^a for v in tab]
            assert min(z.bit_count() for z in tab if z&1)==1 << (d-j)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('kind',choices=['rank','mirror','batch'])
    p.add_argument('n',nargs='*',type=int)
    v=p.parse_args()
    if v.kind=='batch':
        batch()
    elif v.kind=='rank':
        print('n,paired_sites,phase_pairs,target_case,target,types_per_party,physical_entries,rank_F2,rank_F3,rank_F5,rank_F7,rank_F17,rank_for_99pct_energy')
        for n in v.n or [32,48,64,96]:
            for perturb,which in [(False,0),(True,0),(True,1),(True,2)]:
                print(*table(n,perturb,which),sep=',',flush=True)
    else:
        print('n,short_bits,output_bits,middle_bits,multipliers,cosets,word_evaluations')
        for n in v.n or [*range(12,25),64]:
            print(*mirror(n),sep=',',flush=True)
