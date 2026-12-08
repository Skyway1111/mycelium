"""Growing single-transcript witnesses and exact group-OR rank identities."""
from math import comb
from random import Random

import numpy as np

from strip import band


def nominal(n,U):
    a,b=(30*n+32)//64,(27*n+32)//64
    mask=(1 << n)-1
    g=mask^U
    def middle(u):
        z=u&mask
        return z^(z>>a)
    def final(w):
        return (w+((-w*pow(1 << (n%4),-1,15))%15)*(1<<n))//15
    def obs(u):
        y,z=middle(u),middle(u+g)
        x,v=final(y^(y>>b)),final(z^(z>>b))
        return x ^ (x>>(n-4)) ^ v
    return g,middle,final,obs


def split(U,n,p):
    # Split maximal runs without iterating over a multi-million-bit mask.
    runs=[]
    rem=U
    while rem:
        i=(rem&-rem).bit_length()-1
        j=i+((rem>>i)^((rem>>i)+1)).bit_length()-1
        runs.append((i,j)); rem ^= band(i,j)
    d=U.bit_count()
    lists=[]
    for j in range(p):
        lo,hi=j*d//p,(j+1)*d//p
        val=offset=0
        for a,b in runs:
            start,end=max(0,lo-offset),min(b-a,hi-offset)
            if start<end:
                val|=band(a+start,a+end)
            offset+=b-a
        lists.append(val)
    return lists


def transcript(n,U,u,p):
    g,middle,final,_=nominal(n,U)
    b=27*n//64
    mask=(1<<n)-1
    ls=split(U,n,p)
    cuts=[j*n//p for j in range(p+1)]
    out=[]
    for side in (0,g):
        y0=middle(side)
        terms=[(middle(side+(u&part))-(0 if j==0 else y0))&mask for j,part in enumerate(ls)]
        y=middle(side+u)
        assert sum(terms)&mask==y
        w=y^(y>>b)
        ws=[final(w&band(i,j)) for i,j in zip(cuts,cuts[1:])]
        assert sum(ws)&mask==final(w)
        for parts in (terms,ws):
            out.append(tuple(sum(z & ((1<<k)-1) for z in parts)>>k for k in cuts[1:-1]))
    return tuple(out)


def saddle(m,perturb=False):
    n=64*m; b=27*m; A=7*m
    rho=(1-1/(2*2**(113/128)-1))/2
    c=4*round((rho*n-20*m)/8)
    U=band(0,c)|band(A,b+c)
    e=4*(c//16) if perturb else 0
    sites=list(range(max(4,e),c,4))
    r=15*(len(sites)//45)
    assert r and c*7<3*m
    g,middle,final,obs=nominal(n,U)
    target=obs(0)
    rnd=Random(n)
    samples=[(0,0),((1<<r)-1,(1<<r)-1)]
    samples += [((1<<i)-1,(1<<r)-1) for i in sorted({1,14,15,16,r//2,r-1}) if i<=r]
    samples += [(rnd.getrandbits(r),rnd.getrandbits(r)) for _ in range(20)]
    pinned=15|(15<<b)
    first={}
    good=0
    for X,Y in samples:
        low,hi=0,0
        for j in range(r):
            i,k,t=sites[3*j:3*j+3]
            x,y=(X>>j)&1,(Y>>j)&1
            low |= (x<<i)|((1-x)<<k)
            hi |= (y<<i)|((1-y)<<t)
        u=pinned|low|(hi<<b)
        assert (u^((u+g) & ((1<<n)-1)))==g
        for p in (4,7):
            tr=transcript(n,U,u,p)
            assert tr==first.setdefault(p,tr) and not any(tr[1]) and not any(tr[3])
        if perturb:
            for z in (u,u+g):
                v=middle(z)
                w=v^(v>>b)
                assert w% (1<<e)==0
                assert all((w&band(i*n//7,(i+1)*n//7))% (1<<e)==0 for i in range(7))
        physical=obs(u)==target
        assert physical==((X&Y).bit_count()%15==0)
        good+=physical
    # A separate multiplication checks the division convention at this width.
    k2=pow(15,-1,1<<n)
    for z in (u,u+g):
        y=middle(z)
        w=y^(y>>b)
        assert final(w)==((k2*w) & ((1<<n)-1))
    if perturb:
        altered=k2^(rnd.getrandbits(e)<<(n-e))
        for z in (u,u+g):
            y=middle(z);w=y^(y>>b)
            assert ((altered*w)&((1<<n)-1))==final(w)
    return ['saddle_IP_high' if perturb else 'saddle_IP',n,U.bit_count(),r,len(samples),2*len(samples),good,'-']


def interior(m,p):
    n=64*m
    U=band(19*m,26*m)
    g,middle,final,obs=nominal(n,U)
    ls=split(U,n,p)
    pinned=sum(x&-x for x in ls[1:])
    free=U^pinned
    t0=transcript(n,U,pinned,p)
    rng=Random(n+p)
    k1=1|(rng.getrandbits(19*m)<<(n-19*m))
    k2=pow(15,-1,1<<n)^(rng.getrandbits(7*m)<<(n-7*m))
    count=0
    for z in [0,free,*[rng.getrandbits(n)&free for _ in range(28)]]:
        u=pinned|z
        assert transcript(n,U,u,p)==t0
        assert obs(u)&15==(-u*pow(1<<(n%4),-1,15))%15
        for seed in (u,u+g):
            v=middle(seed)
            assert (k1*v)&((1<<n)-1)==v
            w=v^(v>>(27*m))
            assert (k2*w)&((1<<n)-1)==final(w)
        count+=1
    # Coefficients of the iterated Boolean difference on all but four raw bits.
    spare=23*m+4
    assert band(spare,spare+4)&free==band(spare,spare+4)
    variable=free^band(spare,spare+4)
    f=[(-i*pow(1<<(n%4),-1,15))%15 for i in range(15)]
    for i in range(19*m,26*m):
        if (variable>>i)&1:
            step=1<<(i%4)
            f=[v ^ f[(j+step)%15] for j,v in enumerate(f)]
    assert all(any((v&row).bit_count()%2 for v in f) for row in range(1,16))
    assert all(part&variable for part in ls)
    return ['all_lists_'+str(p),n,U.bit_count(),variable.bit_count(),count,count,15,'-']


def ranks():
    rows=[]
    for k in (3,5,7):
        X=np.arange(1<<k,dtype=np.uint16)
        weights=np.bitwise_count(X[:,None]&X).astype(np.int64)
        for f in (0,1,3,6,11,13,14,17):
            offset=(k+f)%15
            labels=[int(any((l+j+offset)%15==0 for j in range(f+1))) for l in range(k+1)]
            A=np.array(labels,dtype=np.int64)[weights]
            if f<=3:
                direct=np.zeros_like(A)
                for x in range(1<<f):
                    for y in range(1<<f):
                        direct |= (weights+(x&y).bit_count()+offset)%15==0
                assert np.array_equal(A,direct)
            for j in range(k):
                v=A.reshape(-1,2,1<<j,1<<k)
                v[:,1]-=v[:,0]
            for j in range(k):
                v=A.reshape(1<<k,-1,2,1<<j)
                v[:,:,1]-=v[:,:,0]
            a=[sum((-1)**(j-l)*comb(j,l)*labels[l] for l in range(j+1)) for j in range(k+1)]
            assert np.array_equal(A,np.diag([a[int(z).bit_count()] for z in X]))
            ranks=[]
            for p in (2,3,5,7,0):
                diag=np.diag(A)%p if p else np.diag(A)
                actual=int(np.count_nonzero(diag))
                assert actual==sum(comb(k,j) for j,v in enumerate(a) if (v%p if p else v))
                ranks.append(actual)
            rows.append(['group_rank',2*k,k,f,1<<(2*k),5,0,'/'.join(map(str,ranks))])
    return rows


if __name__=='__main__':
    print('family,n_or_minor_bits,cube_or_minor_dim,minor_or_degree_or_group,entries,transcript_or_field_checks,accepted_or_rows,ranks_mod_2_3_5_7_Q',flush=True)
    for row in [*ranks(),interior(112,4),interior(112,7),saddle(28*160),saddle(28*320),saddle(28*320,True)]:
        print(*row,sep=',',flush=True)
