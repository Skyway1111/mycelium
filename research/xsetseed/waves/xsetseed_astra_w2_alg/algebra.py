import json, operator, random, subprocess, sys, time
from pathlib import Path
from mq import *
from polar import polar

def graph_slice(I,f,trial):
    n=I['n'];m,a,b=params(n);rng=random.Random(70021+trial)
    # Rows use bit zero for the RHS, as in the affine-wire encoding.
    eq=[(r<<1)|(I['t']>>i&1) for i,r in enumerate(I['rows'])]
    for j in range(n):
        for k in (j+1,n+j+1):
            if 2*n-len(eq)==f:break
            row=(1<<k)|rng.getrandbits(1)
            if rank([w>>1 for w in eq]+[1<<(k-1)])>len(eq):eq.append(row)
        if 2*n-len(eq)==f:break
    sub=linear_basis(eq)
    free=[k for k in range(1,2*n+1) if k not in sub]
    idx={i:2<<j for j,i in enumerate(free)}
    def rewrite(v):return (v&1)^total(idx[k] for k in nonzero(v&~1))
    wires=[rewrite(sub.get(k,1<<k)) for k in range(1,2*n+1)]
    c=Circuit(f)
    def inv(x,s,K):
        w=c.mul(x,pow(K,-1,1<<n))
        for i in reversed(range(n-s)):w[i]^=w[i+s]
        return w
    u,uh=[inv(inv(x,b,K2),a,K1) for x in [wires[:n],wires[n:]]]
    diff=[p^q for p,q in zip(c.add(u,[G>>j&1 for j in range(n)]),uh)]
    # Numerically reconstruct output pair then compute both inverse permutations.
    ref=[]
    def inverse(x):
        for k,s in [(K2,b),(K1,a)]:
            x=x*pow(k,-1,1<<n)&m
            j=s
            while j<n:x^=x>>j;j*=2
        return x
    for v in range(1<<f):
        va=2*v+1
        z=sum(((v0&va).bit_count()%2)<<j for j,v0 in enumerate(wires))
        assert all(((z&r).bit_count()&1)==(I['t']>>j&1) for j,r in enumerate(I['rows']))
        if (inverse(z&m)+G)&m==inverse(z>>n):ref.append(v)
    return c,diff,ref

def specimen(n,f,trial,kind,extraD=False):
    I=generate(n,trial)
    if kind=='graph':return graph_slice(I,f,trial)
    pos,base,coord=slice_spec(n,f,trial,kind)
    c,eq=circuit(I,pos,base,coord,extraD)
    ref=oracle_slice(I,pos,base,coord)
    if coord=='first':ref=[x^(x>>params(n)[1]) for x in ref]
    return c,eq,sorted(sum(((x>>p)&1)<<i for i,p in enumerate(pos)) for x in ref)

def source_xl(rows,f,deg):
    # A packed coefficient per squarefree monomial, little-endian binary index.
    masks=[]
    for j in range(f):
        block=1<<(1<<j)
        masks.append(((1<<(1<<f))-1)//(block+1))
    def shift(q,j):return (q&~masks[j])^((q&masks[j])<<(1<<j))
    polys=[sum(1<<m for m in ms) for ms in rows]
    from itertools import combinations
    multipliers=[s for k in range(deg+1) for s in combinations(range(f),k)]
    piv={};words=0;rx=0;visited=0;proof=None
    for mi,s in enumerate(multipliers):
        for j,p in enumerate(polys):
            v=p
            for bit in s:v=shift(v,bit)
            tag=1<<(mi*len(polys)+j);visited+=1
            while v:
                if v==1:
                    factors=[]
                    for idx in nonzero(tag):
                        q,r=divmod(idx,len(polys));factors.append([r,list(multipliers[q])])
                    check=0
                    for r,bits in factors:
                        h=polys[r]
                        for bit in bits:h=shift(h,bit)
                        check^=h
                    assert check==1
                    proof=factors;break
                i=v.bit_length()-1
                if i not in piv:piv[i]=(v,tag);break
                w,g=piv[i];rx+=1;words+=(w.bit_length()+63)//64+(g.bit_length()+63)//64
                v^=w;tag^=g
            if proof:break
        if proof:break
    return dict(rows=visited,rank=len(piv),row_xors=rx,row_xor_words=words,refuted=proof is not None,proof=proof)

def pdd(c,eq,ref,xldeg):
    def line(w):
        bits=list(nonzero(w))
        return ' '.join(map(str,[len(bits),*bits]))
    inp='\n'.join([f'0 {c.f} {len(c.gates)} {len(eq)} {int(xldeg>=0)}',
                   *(line(v) for a,b,_ in c.gates for v in (a,b)),*(line(v) for v in eq)])+'\n'
    start=time.perf_counter()
    exe=__import__('os').environ.get('ALG_EXE','packed')
    result=subprocess.run(['./'+exe],input=inp,text=True,capture_output=True,check=True,timeout=35)
    rows=result.stdout.splitlines();status,*rest=rows[-1].split();vals=list(map(int,rest))
    rec=dict(status=status,encoding=exe,poly_wall=time.perf_counter()-start)
    rec.update(dict(zip(('apply','cache_misses','nodes') if exe=='pdd' else ('block_mult_calls','small_mult_calls','word_xors'),vals[:3])))
    if status=='ok':
        if exe=='packed':rec['low_degree_dimensions']=list(map(int,rows.pop(-2).split()[1:]))
        t,nn,*ans=vals[3:];assert nn==len(ans) and sorted(ans)==ref
        rec.update(extracted_monomials=t,solutions=sorted(ans))
        if xldeg>=0:
            perms=[list(map(int,l.split()))[1:] for l in rows[:-1]]
            rec.update(max_degree=max((v.bit_count() for p in perms for v in p),default=0))
            start=time.perf_counter();rec['xl']=source_xl(perms,c.f,xldeg);rec['xl_wall']=time.perf_counter()-start
            assert not rec['xl']['refuted'] or not ref
    return rec

def run(n,f,trial,kind,xldeg,do_polar,extraD):
    start=time.perf_counter();c,eq,ref=specimen(n,f,trial,kind,extraD)
    rec=dict(n=n,f=f,trial=trial,kind=kind,extraD=extraD,oracle=ref,gates=len(c.gates),and_requests=c.cnt['and_requests'],prepare_with_oracle=time.perf_counter()-start)
    if do_polar:
        start=time.perf_counter();refuted,stages,ops=polar(c,eq)
        assert not refuted or not ref
        rec['polar']=dict(refuted=refuted,wall=time.perf_counter()-start,stages=stages,ops=ops)
    rec.update(pdd(c,eq,ref,xldeg));return rec
if __name__=='__main__':
    n,f,s=map(int,sys.argv[1:4]);print(json.dumps(run(n,f,s,sys.argv[4],int(sys.argv[5]),int(sys.argv[6]),int(sys.argv[7]))))
