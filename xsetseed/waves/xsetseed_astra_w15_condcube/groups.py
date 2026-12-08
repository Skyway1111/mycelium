"""All group-OR supports from a width-15 factorization, plus projected native occupancies."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'xsetseed_astra_w13_fullcube'))
from cubes import K1, K2, parameters, physical, reverse
from strip import description, mix

ALL=(1<<15)-1


def rotate(mask,j):
    return ((mask<<j)|(mask>>(15-j)))&ALL


def support(groups,base,free):
    result=1
    for group in groups:
        positions=sum(z for z in group)
        local={weight for z,weight in patterns(group) if ((z^base)&positions&~free)==0}
        out=0
        for v in local:
            out |= rotate(result,v)
        result=out
        if result==ALL: return ALL
    return result


def patterns(group):
    if len(group)==1:
        b=group[0]
        return ((0,0),(b,b%15))
    b,h=group
    return ((0,0),(b,b%15),(h,(h+b)%15),(h|b,h%15))


def block_seeds(groups,base,free,allowed):
    """Emit compatible raw assignments using the suffix residue sets."""
    options=[]
    reach=[1]*(len(groups)+1)
    for group in groups:
        owned=sum(group)
        options.append([(z,v) for z,v in patterns(group) if not ((z^base)&owned&~free)])
    for i in reversed(range(len(groups))):
        value=0
        for _,v in options[i]: value |= rotate(reach[i+1],v)
        reach[i]=value
    def emit(i,need,z):
        if not (need&reach[i]): return
        if i==len(groups):
            yield z
            return
        for word,res in options[i]:
            yield from emit(i+1,rotate(need,(-res)%15),z|word)
    yield from emit(0,allowed,0)


def modular(n,wide):
    s,end,c,U,g,C=description(n,wide)
    b=(27*n+32)//64
    groups=[(1<<i,1<<(b+i)) for i in range(c)]
    single=[1<<i for i in range(s,b)]
    while 2*c+len(single)>20: single.pop()
    groups.extend((z,) for z in single)
    a=[1<<i for i in range(c)]+single[::2]
    h=[1<<(b+i) for i in range(c)]+single[1::2]
    d=len(a)+len(h)
    q=pow(15,-1,1<<n)
    obs=[]
    for j in range(15):
        top=((j<<(n-end))//15)<<end
        other=(top+q*C)% (1<<n)
        obs.append(top ^ other ^ (top>>(n-4)))
    assert len(set(obs))==15
    for gsize in sorted({min(len(a),len(h),max(1,d//5)),min(len(a),len(h),max(1,d//3))}):
        gmask=sum(a[:gsize]+h[:gsize])
        fixed=a[gsize:]+h[gsize:]
        layout=a[:gsize]+h[:gsize]+fixed
        ids=np.arange(1<<d,dtype=np.uint64)
        raw=np.zeros_like(ids)
        for j,bit in enumerate(layout): raw |= ((ids>>j)&1)*bit
        x=mix(raw,n,1,q)
        label=x ^ (x>>(n-4)) ^ mix(raw+g,n,1,q)
        # Physical targets are computed through both complete mixer branches.
        residues=np.full(len(ids),255,dtype=np.uint8)
        for j,t in enumerate(obs): residues[label==t]=(-j*(1<<n))%15
        assert np.all(residues<15)
        direct=np.bitwise_or.reduce((np.uint16(1)<<residues.astype(np.uint16)).reshape(-1,1<<(2*gsize)),axis=1)
        exact=[]
        for i in range(len(direct)):
            origin=int(raw[i<<(2*gsize)])
            exact.append(support(groups,origin,gmask))
        assert np.array_equal(direct,exact)
        # Every projected target compares after merging the full-target labels.
        projection=[0]*15
        for j,t in enumerate(obs): projection[(-j*(1<<n))%15]=((t>>1)^t)&3
        projected=np.array([sum(1<<v for v in {projection[i] for i in range(15) if code>>i&1}) for code in exact])
        obs2=((label>>1)^label)&3
        physical2=np.bitwise_or.reduce((np.uint8(1)<<obs2.astype(np.uint8)).reshape(-1,1<<(2*gsize)),axis=1)
        assert np.array_equal(projected,physical2)
        hits=[0,0]
        allowed_projected=sum(1<<z for z in range(15) if projection[z]==projection[0])
        block=1<<(2*gsize)
        for j in range(len(direct)):
            sl=slice(j*block,(j+1)*block)
            origin=int(raw[j*block])
            for k,(allowed,truth) in enumerate([(1,residues[sl]==0),(allowed_projected,obs2[sl]==projection[0])]):
                expected=np.sort(raw[sl][truth])
                found=np.fromiter(block_seeds(groups,origin,gmask,allowed),dtype=np.uint64)
                found.sort()
                assert np.array_equal(expected,found)
                hits[k]+=len(found)
        yield [n,'wide' if wide else 'saddle',d,gsize,0,len(ids),len(exact),sum(int(v).bit_count() for v in exact),sum(v==ALL for v in exact),*hits]


def dense(n,kind):
    d=round((1-1/(2*2**(113/128)-1))*n/2)
    base,free,_=physical(n,kind,d)
    a,b,g=parameters(n,kind)
    ids=np.arange(1<<d,dtype=np.uint64)
    raw=np.full_like(ids,base)
    for k,i in enumerate(i for i in range(n) if (free>>i)&1):
        raw |= ((ids>>k)&1)<<i
    syn=mix(raw,n,K1,K2)^reverse(mix(raw+g,n,K1,K2),n)
    injective=len(np.unique(syn))==len(ids)
    for f in sorted({max(1,d//5),max(1,d//3)}):
        m=1<<(2*f)
        k=d//2
        group=((ids>>f)&((1<<(k-f))-1))|((ids>>(k+f))<<(k-f))
        for r in sorted({min(4,n),min(8,n),min(12,n),min(16,n),d,n}):
            labels=syn&((1<<r)-1)
            order=np.lexsort((labels,group))
            gg,v=group[order],labels[order]
            count=int(1+np.count_nonzero((v[1:]!=v[:-1])|(gg[1:]!=gg[:-1])))
            if r==n and injective: assert count==len(ids)
            yield [n,'dense_'+kind,d,f,r,len(ids),len(ids)//m,count,int(injective),'-','-']


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('n',nargs='*',type=int)
    args=ap.parse_args()
    print('n,family,d,free_per_party,projected_rows,raw_points,blocks,distinct_postings,saturated_or_injective,full_reported,projected_reported',flush=True)
    for n in args.n or [*range(12,25),64]:
        for gen in [modular(n,False),modular(n,True),dense(n,'prod'),dense(n,'alt')]:
            for row in gen: print(*row,sep=',',flush=True)
