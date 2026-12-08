"""Exact native and reduced-width transforms, physical split carries, and ordered-cube reporters."""
import argparse
import csv
from pathlib import Path
from random import Random
import sys
import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent / 'xsetseed_astra_w11_carrycube'))
from census import K1, K2, parameters

U = np.uint64


def rank(words, n, basis=None):
    rows = {} if basis is None else basis
    for raw in words:
        if len(rows)==n:
            break
        v=int(raw)
        while v:
            i=v.bit_length()-1
            if i not in rows:
                rows[i]=v
                break
            v^=rows[i]
    return len(rows)


def reverse(word,n):
    z=np.asarray(word,dtype=U)
    for step,mask in [(1,0x5555555555555555),(2,0x3333333333333333),(4,0x0f0f0f0f0f0f0f0f),
                      (8,0x00ff00ff00ff00ff),(16,0x0000ffff0000ffff),(32,0xffffffff)]:
        z=((z>>step)&mask)|((z&mask)<<step)
    return z>>(64-n)


def shift(z,s):
    return z^(z>>s)


def anf(values):
    coef=values.copy()
    for j in range((len(coef)-1).bit_length()):
        chunk=coef.reshape(-1,2,1<<j)
        chunk[:,1]^=chunk[:,0]
    return coef


def min_degree(coef,weight,n):
    rows={}
    for degree in range(int(weight.max()),-1,-1):
        rank(coef[weight==degree],n,rows)
        if len(rows)==n:
            return degree
    return -1


def spectrum(words, functional):
    w=(1-2*(np.bitwise_count(words&functional).astype(np.int32)&1))
    for j in range((len(w)-1).bit_length()):
        part=w.reshape(-1,2,1<<j)
        first=part[:,0].copy()
        part[:,0]+=part[:,1]
        part[:,1]=first-part[:,1]
    assert int(np.dot(w.astype(np.int64),w.astype(np.int64)))==len(w)**2
    return int(np.count_nonzero(w)),int(np.abs(w).max())


def depth(left,right,mask):
    # A carry travels one bit on generation, then one more for each propagating position.
    generator=((left&right)<<1)&mask
    prop=left^right
    longest=0
    count=0
    while np.any(generator):
        count+=int(np.count_nonzero(generator))
        longest+=1
        generator=((generator&prop)<<1)&mask
    return longest,count


def physical(n,family,d):
    a,_,g=parameters(n,family)
    m=(1<<n)-1
    rnd=Random((n<<12)+d+(family=='alt'))
    middle=((1<<a)-1)<<a
    for _ in range(1_000_000):
        u=rnd.getrandbits(n)
        raw=m^(u^((u+g)&m))
        pins=raw & middle & ((raw<<a)|(raw>>a))
        free=raw^pins
        if free.bit_count()==d:
            return u&~free,free,raw
    raise ValueError('no sampled saddle trace')


def quadratic_span(obs,n,other=None):
    size=1+n+n*(n-1)//2
    sample=Random(601+n).sample(range(len(obs)),min(len(obs),2*size+64))
    def features():
        for idx in sample:
            v=int(obs[idx])
            if other is not None:v|=int(other[idx])<<(n//2)
            bits=1|(v<<1);k=n+1
            for i in range(n-1):
                if v>>i&1:bits|=(v>>(i+1))<<k
                k+=n-i-1
            yield bits
    return rank(features(),size)


def more_differences(table,d,n):
    # Enumerate genuine four-point derivatives with one fixed row and up to 128 anchor columns.
    bits=min(27,n,d+7)
    seen=np.zeros(1<<bits,dtype=np.bool_)
    mask=(1<<bits)-1
    step=max(1,table.shape[1]//128)
    for row in table:
        v=(row^table[0,:])&mask
        seen[v[:,None]^v[None,::step]]=True
    return int(np.count_nonzero(seen))


def native(n,family):
    a,b,g=parameters(n,family)
    m=(1<<n)-1
    d=round(.313983*n)
    base,free,raw=physical(n,family,d)
    points=1<<d
    ids=np.arange(points,dtype=U)
    u=np.full(points,base,dtype=U)
    for j,bit in enumerate(i for i in range(n) if free>>i&1):
        u|=((ids>>j)&1)<<bit
    assert np.all((u^((u+g)&m))==(m^raw))
    assert free&(free>>a)==0
    observed=np.zeros_like(u)
    top=np.zeros_like(u)
    split=d//2
    dep=[]
    pair_words=[]
    for side,seed in enumerate((u,(u+g)&m)):
        y=(shift(seed,a)*K1)&m
        # Rebuild using independently signed integer coefficients at every vertex.
        rebuild=np.full(points,y[0],dtype=U)
        for j in range(d):
            delta=(int(y[1<<j])-int(y[0]))&m
            rebuild+=((ids>>j)&1)*delta
        assert np.array_equal(rebuild&m,y)
        left=np.tile(y[:1<<split],points>>split)
        right=np.repeat(y[::1<<split]-y[0],1<<split)
        assert np.array_equal((left+right)&m,y)
        w=shift(y,b)
        assert np.array_equal(w>>(n-b),y>>(n-b))
        x=(K2*w)&m
        lo=(K2*(w&((1<<(n//2))-1)))&m
        hi=(K2*(w&~U((1<<(n//2))-1)))&m
        assert np.array_equal((lo+hi)&m,x)
        dep.extend([*depth(left,right,m),*depth(lo,hi,m)])
        top|=(y>>(n-b))<<(side*b)
        pair_words.append(x)
        observed^=reverse(x,n) if side else x
    coef=anf(observed); topcoef=anf(top);weight=np.bitwise_count(ids)
    stars=[rank(coef[((ids&1)!=0)&((ids&(1<<j))!=0)],n) for j in range(1,d)]
    mixed=((ids&((1<<split)-1))!=0)&((ids>>split)!=0)
    anchored=observed.reshape(-1,1<<split)
    four=anchored^anchored[:1,:]^anchored[:,:1]^anchored[0,0]
    palettes=[]
    for parts in (2,4):
        residual=observed^observed[0]
        for j in range(parts):
            lo=j*d//parts
            group=((1<<((j+1)*d//parts))-1)^((1<<lo)-1)
            residual^=observed[ids&group]^observed[0]
        palettes.append(len(np.unique(residual)))
    sample=Random(14513+n).sample(range(points),min(points,8*n))
    left,right=pair_words
    pair_span=rank((int(left[i]^left[0])|(int(right[i]^right[0])<<n) for i in sample),2*n)
    quad=quadratic_span(observed,n)
    pair_quad=quadratic_span(left,2*n,right)
    derivative_count=more_differences(anchored,d,n)
    binary=np.packbits((anchored&1).astype(np.uint8),axis=1,bitorder='little')
    scalar_rank=rank((int.from_bytes(row.tobytes(),'little') for row in binary),anchored.shape[1])
    distinct=len(np.unique(observed))
    rng=Random(n*107+(family=='prod'))
    funcs=[1,1<<(n//2),rng.getrandbits(n)|1]
    walsh=[num for f in funcs for num in spectrum(observed,f)]
    top_rank=rank(topcoef[1:],2*b)
    return [n,family,d,hex(base),hex(free),points,distinct,pair_span,rank(coef[1:],n),
            min_degree(coef,weight,n),int(weight[coef!=0].max()),int(np.count_nonzero(coef)),
            min(stars),rank(topcoef[mixed],2*b),top_rank,int(weight[topcoef!=0].max()),
            len(np.unique(four)),derivative_count,quad,pair_quad,scalar_rank,*palettes,*walsh,*dep]


def linear(w,cols,n):
    out=np.zeros_like(w)
    for j in range(0,n,8):
        table=[0]*256
        for t in range(1,256):
            bit=t&-t
            k=j+bit.bit_length()-1
            table[t]=table[t^bit]^(cols[k] if k<n else 0)
        out^=np.array(table,dtype=U)[(w>>j)&255]
    return out


def ordered_reporter(n,base,free,g,k1,k2,precision,num,den,L,B):
    """Construct the quotient guard from O(d) physical evaluations; scan only live targets."""
    a,b,_=parameters(n,'prod')
    N=1<<n; m=N-1; low=(1<<precision)-1
    assert (den*k2-num)&low==0 and den>0 and den%2
    sites=[i for i in range(n) if free>>i&1]
    assert not free&(free>>a) and not base&free
    chart=[]
    for offset,cols in ((0,L),(g,B)):
        def middle(z):
            return (k1*shift((z+offset)&m,a))&m
        y0=middle(base)
        coeff=[(middle(base+(1<<i))-y0+N//2)%N-N//2 for i in sites]
        start=y0+sum(min(v,0) for v in coeff)
        end=y0+sum(max(v,0) for v in coeff)
        ell=min(n,(end-start).bit_length())
        cut=min(ell,precision)
        points=set()
        if ell>=precision:points.add(0)
        else:
            step=1<<ell
            for block in range(start//step,end//step+1):
                w=(shift((block*step)&m,b)&low)&~(step-1)
                l,h=sorted((num*w,num*(w+step-1)))
                for t in range(den):
                    lo=(l+(t<<precision))//(den*step)
                    hi=(h+(t<<precision))//(den*step)
                    points.update((z*step)&low for z in range(lo,hi+1))
        chart.append((cols,cut,points))
    piv={}
    for cols,cut,_ in chart:
        for i in [*range(cut),*range(precision,n)]:rank([cols[i]],n,piv)
    order=sorted(piv,reverse=True)
    def rem(v):
        for i in order:
            if v>>i&1:v^=piv[i]
        return v
    projected=[]
    for cols,cut,points in chart:
        projected.append({rem(int(v)) for v in linear(np.array(sorted(points),dtype=U),cols,n)})
    allowed={v^w for v in projected[0] for w in projected[1]}
    def report(target):
        if rem(target) not in allowed:return False,[]
        ids=np.arange(1<<len(sites),dtype=U)
        u=np.full_like(ids,base)
        for j,i in enumerate(sites):u|=((ids>>j)&1)<<i
        def f(z):return (k2*shift((k1*shift(z&m,a))&m,b))&m
        obs=linear(f(u),L,n)^linear(f(u+g),B,n)
        return True,[int(v) for v in u[obs==target]]
    return report,(len(piv),len(allowed),*[len(points) for _,_,points in chart])


def full_span(n,sign):
    a,b,_=parameters(n,'prod')
    d=round(.313983*n); H=1<<d; N=1<<n;m=N-1;g=N-H
    q=9
    while 2*q//9<=n:q*=3
    k2=sign*pow(q,-1,N)%N
    def obs(u):
        y=shift(shift(u,a),b)
        return (y*k2)&m
    raw=np.arange(H,dtype=U)
    left=obs(raw);right=obs((raw+g)&m)
    c=int(shift(shift(g,a),b))
    assert np.array_equal(shift(shift(raw+g,a),b),raw^c)
    # Select a reproducible invertible right half that gives the largest available span.
    rng=Random(n*401+sign)
    B=None
    sample=sorted({0,*range(min(H,2*q+1)),*(q<<i for i in range(d) if q<<i<H)})
    lrank=rank(left^left[0],n)
    want=min(n,max(lrank,1))
    for _ in range(200):
        rows={}
        columns=[]
        while len(columns)<n:
            v=rng.getrandbits(n)
            if rank([v],n,rows)>len(columns):columns.append(v)
        ss=left[sample]^linear(right[sample],columns,n)
        if rank(ss^ss[0],n)>=want:
            B=columns
            break
    if B is None:raise RuntimeError('no full-span matrix')
    S=left^linear(right,B,n)
    assert rank(B,n)==n
    # An independent scalar oracle for the selected targets.
    def scalar(u):
        def f(z):
            y=shift(z&m,a);return k2*shift(y,b)&m
        h=f(u+g);v=f(u)
        while h:
            bit=h&-h
            v^=B[bit.bit_length()-1]
            h^=bit
        return v
    other=rng.getrandbits(n)
    choice=next((int(v) for v in S if int(v)!=other),int(S[0]))
    targets=[choice,other,scalar(H-1)]
    report,stats=ordered_reporter(n,0,H-1,g,1,k2,n,sign,q,[1<<i for i in range(n)],B)
    oracle={t:[] for t in targets}
    for u in range(H):
        v=scalar(u)
        if v in oracle:oracle[v].append(u)
    pairs=[]
    for t in targets:
        survives,answers=report(t)
        assert answers==oracle[t]
        pairs.extend([int(survives),len(answers)])
    return [n,d,sign,q,hex(k2),H,lrank,rank(S^S[0],n),len(np.unique(S)),*stats,*pairs]


def partial(n,family):
    a,b,g=parameters(n,'prod')
    d=round(.313983*n); N=1<<n; H=1<<d; m=N-1
    rng=Random(0xb33*n+family)
    p=n//2; q=3; c=5 if family else -3
    k2=(c*pow(q,-1,1<<p))%(1<<p) | (rng.getrandbits(n-p)<<p)
    L=[1<<i for i in range(n)]
    B=L if family else L[::-1]
    if family:
        base=0;free=H-1;g=N-H;k1=1
    else:
        base,free,_=physical(n,'prod',d);k1=K1&m
    report,stats=ordered_reporter(n,base,free,g,k1,k2,p,c,q,L,B)
    ids=np.arange(H,dtype=U)
    u=np.full_like(ids,base)
    for j,pos in enumerate(i for i in range(n) if free>>i&1):
        u|=((ids>>j)&1)<<pos
    def branch(z):return k2*shift((k1*shift(z&m,a))&m,b)&m
    left=branch(u);right=branch(u+g)
    obs=left^(right if family else reverse(right,n))
    result=[]
    for t in [int(obs[H//3]),rng.getrandbits(n)]:
        passed,answers=report(t)
        ref=[int(v) for v in u[obs==t]]
        assert answers==ref
        result.extend((int(passed),len(answers)))
    return [n,d,'aligned' if family else 'bitreverse',H,*stats,*result]


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('task',choices=['dense','ordered','partial'])
    p.add_argument('widths',nargs='*',type=int)
    arg=p.parse_args()
    w=csv.writer(sys.stdout,lineterminator='\n')
    if arg.task=='dense':
        w.writerow('n,stride,d,base,free,H,distinct,pair_span_lb,span,mindegree,maxdegree,vector_terms,min_star,top_mixed,top_span,top_degree,anchored_distinct,projected_differences,quadratic_rank_lb,pair_quadratic_rank_lb,bit0_matrix_rank,two_palette,four_palette,walsh0_support,walsh0_max,walshmid_support,walshmid_max,walshdense_support,walshdense_max,left_add_depth,left_add_depth_sum,left_mul_depth,left_mul_depth_sum,right_add_depth,right_add_depth_sum,right_mul_depth,right_mul_depth_sum'.split(','))
    elif arg.task=='partial':
        w.writerow('n,d,matrix,H,plane_rank,cosets,left_blocks,right_blocks,planted_gate,planted_hits,uniform_gate,uniform_hits'.split(','))
    else:
        w.writerow('n,d,sign,q,k2,H,left_span,full_span,distinct,plane_rank,cosets,left_blocks,right_blocks,planted_gate,planted_hits,uniform_gate,uniform_hits,last_gate,last_hits'.split(','))
    func,reps={'dense':(native,('prod','alt')),'ordered':(full_span,(1,-1)),'partial':(partial,(0,1))}[arg.task]
    for n in arg.widths or [*range(12,25),64]:
        for rep in reps:
            w.writerow(func(n,rep))
            sys.stdout.flush()
