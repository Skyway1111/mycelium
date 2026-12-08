from shared import band, lin, matrix, mix, oracle, saddle_dimension, shifts
import folded22 as folded


def check(n,suite,rng):
    d=saddle_dimension(n)
    G,free=folded.chart(n)
    if suite=="balanced":
        return balanced_check(n,rng)
    if suite=="spectrum":
        return spectrum_check(n,rng)
    if suite=="affine":
        return affine_check(n,rng)
    if suite=="runs":
        return paired_runs(n,rng)
    if suite=='folded':
        for idx,e in enumerate([0,max(1,(9*n+32)//64),max(1,(10*n+32)//64)]):
            if free.bit_length()>n-e:
                continue
            k1=1|(((rng.getrandbits(e)|1)<<(n-e)) if e else 0)
            k2=0x94d049bb133111eb if n==64 and idx==1 else rng.getrandbits(n)|1
            L,H=matrix(n,rng,'full' if idx!=2 else 'split')
            u=rng.getrandbits(n)&free
            t=lin(L,mix(u,n,k1,k2))^lin(H,mix(u+G,n,k1,k2))
            if idx==2 and n%3==0:
                t^=1
            ref=oracle(n,k1,k2,G,L,H,t,0,free)
            cnt=[0,0,0]
            got=sorted(folded.report(n,k1,k2,L,H,t,cnt))
            assert got==ref,(n,idx,got[:10],ref[:10])
            print(n,'folded'+str(idx),1<<d,len(got),*cnt,sep=',',flush=True)
    else:
        raise ValueError(suite)


def paired_runs(n,rng):
    import long_runs
    a,b=shifts(n)
    d=saddle_dimension(n)
    m=a-d
    ell=min(m-1,max(0,(9*n+32)//64))
    p=min(b,max(m,(21*n+32)//64))
    for idx,(k1,mode) in enumerate(((rng.getrandbits(n)|1,'auto'),(1,'buckets'),(3,'buckets'),(rng.getrandbits(n)|1,'list'))):
        k2=1|((rng.getrandbits(n-p)|1)<<p)
        plan=long_runs.strategy(n,d,k1,ell,mode)
        G,base,raw,_,seeds,_=plan
        L,H=matrix(n,rng,'full' if idx!=3 else 'split')
        u=base|(rng.getrandbits(n)&raw)
        if idx in (1,2):
            u=next(seeds(),u)
        t=lin(L,mix(u,n,k1,k2))^lin(H,mix(u+G,n,k1,k2))
        if idx==3 and n%3==0:
            t^=1
        cnt=[0,0,0]
        ref=oracle(n,k1,k2,G,L,H,t,base,raw)
        got=sorted(long_runs.report(n,d,k1,k2,p,ell,L,H,t,plan,cnt))
        assert got==ref,(n,idx,got[:8],ref[:8])
        print(n,'runs'+str(idx),1<<d,len(got),*cnt,sep=',',flush=True)


def balanced_check(n,rng):
    from balanced import report
    G,free=folded.chart(n)
    a,b=shifts(n)
    p=max(b,free.bit_length(),(28*n+32)//64)
    z=min(n-p,(18*n+32)//64)
    for ix in range(2):
        k1=1|((rng.getrandbits(n-p)|1)<<p)
        k2=1|((rng.getrandbits(n-p)|1)<<p)
        L,H=matrix(n,rng,'full' if ix==0 else 'split')
        u=rng.getrandbits(n)&free
        t=lin(L,mix(u,n,k1,k2))^lin(H,mix(u+G,n,k1,k2))
        if ix and n%3==0:
            t^=1
        cnt=[0,0,0]
        ref=oracle(n,k1,k2,G,L,H,t,0,free)
        got=sorted(report(n,k1,k2,p,z,L,H,t,cnt))
        assert got==ref,(n,ix,got[:8],ref[:8])
        print(n,'balanced'+str(ix),1<<free.bit_count(),len(got),*cnt,sep=',',flush=True)


def spectrum_check(n,rng):
    import spectrum22
    a,b=shifts(n)
    d=saddle_dimension(n)
    for ix,p in enumerate((max(b,(31*n+32)//64),b)):
        k1=1|((rng.getrandbits(n-p)|1)<<p)
        k2=rng.getrandbits(n)|1
        G,base,free=spectrum22.chart(n,d,k1)
        L,H=matrix(n,rng,'full' if ix==0 else 'split')
        u=base|(rng.getrandbits(n)&free)
        t=lin(L,mix(u,n,k1,k2))^lin(H,mix(u+G,n,k1,k2))
        if ix and n%3==0:
            t^=1
        cnt=[0,0,0]
        ref=oracle(n,k1,k2,G,L,H,t,base,free)
        got=sorted(spectrum22.report(n,d,k1,k2,L,H,t,cnt))
        assert got==ref,(n,ix,got[:8],ref[:8])
        print(n,'spectrum'+str(ix),1<<d,len(got),*cnt,sep=',',flush=True)


def affine_check(n,rng):
    from affine22 import chart,report
    from shared import domain, forward, table, U64, vmul
    d=saddle_dimension(n)
    a,b=shifts(n)
    j=n-a
    raw=band(j,j+d)
    for ix in range(2):
        k1,k2=rng.getrandbits(n)|1,rng.getrandbits(n)|1
        if n==64 and ix==0:
            k1,k2=0xbf58476d1ce4e5b9,0x94d049bb133111eb
        pin=rng.getrandbits(d) if ix else 0
        G,base,dirs=chart(n,d,k1,pin)
        assert G==chart(n,d,k1,0)[0]
        L,H=matrix(n,rng,'full' if ix==0 else 'split')
        u=base^lin(dirs,rng.getrandbits(d))
        t=lin(L,mix(u,n,k1,k2))^lin(H,mix(u+G,n,k1,k2))
        if ix and n%3==0:
            t^=1
        ref=[]
        lt,ht=table(L),table(H)
        for high in domain(0,raw):
            seeds=U64(base)^high^(high>>U64(a))
            xl,_=forward(seeds,n,k1,k2)
            xh,_=forward(seeds+U64(G),n,k1,k2)
            ref.extend(map(int,seeds[(vmul(xl,lt)^vmul(xh,ht))==U64(t)]))
        ref.sort()
        cnt=[0,0,0]
        got=sorted(report(n,d,k1,k2,L,H,t,cnt,pin))
        assert got==ref,(n,ix,got[:8],ref[:8])
        print(n,'affine'+str(ix),1<<d,len(got),*cnt,sep=',',flush=True)
