from common import *
import argparse, time
def quad(y,n):
    f=y; pos=n
    for j in range(1,n):
        if y>>j&1: f|=(y&((1<<j)-1))<<pos
        pos+=j
    return f
def diag(y,x,n):
    f=quad(y,n); off=n*(n+1)//2
    while y:
        bit=y&-y; j=bit.bit_length()-1
        f|=x<<(off+j*n); y-=bit
    return f
def scalarrows(arcs,kind,n):
    l,r=arcs;s=l^r
    if kind=='linear':return list(map(int,s))
    if kind=='quad':return [quad(int(y),n) for y in s]
    return [diag(int(y),int(x),n) for y,x in zip(s,r)]
def run(n,deep):
    m=Model(n); rng=random.Random(807+n); prng=np.random.default_rng(702+n)
    bases=[]
    for name,v in adapted(m):
        bases.append((name,v,complement(n,v,rng)))
    axes=[1<<i for i in range(n)]
    # Additive summands both vary on overlapping bits, unlike a low/high concatenation.
    bases.extend([('add_overlap',axes[:(n+1)//2+2],axes[n//2:]),
                  ('add_odd_units',[(3*i)&m.m for i in axes[:(n+1)//2]],[(5*i)&m.m for i in axes[(n+1)//2:]])])
    out=[]
    for name,A,B in bases:
        at,bt=tables(A),tables(B)
        op=(lambda x,y:(x+y)&m.m) if name.startswith('add') else np.bitwise_xor
        for s,e in [(5,0),(3,8),(4,9),(0,5),(8,3),(2,7)]:
            kinds=['linear']
            if s in (5,3,4) and (n<25 or s==5) and (name in ('joint_low','add_overlap') or (n in (12,16,24) and s==5)):
                kinds.append('quad')
            if s==5 and name=='joint_low' and n in (12,16,24,64) and deep:kinds.append('diag')
            for kind in kinds:
                D=n if kind=='linear' else n*(n+1)//2+(n*n if kind=='diag' else 0)
                z=prng.bit_generator.random_raw(1)&m.m
                def values(x):return scalarrows(m.arcs(x,s,e),kind,n)
                c=values(z)[0]; piv={}; witnesses=[]; mod=n; active=0
                exact=False
                # All points for very small thin domains when saturation fails are optional.
                samples=max(192,D+96)
                ix=prng.bit_generator.random_raw(samples)&((1<<len(A))-1)
                iy=prng.bit_generator.random_raw(samples)&((1<<len(B))-1)
                xx,yy=mat(at,ix),mat(bt,iy)
                # XOR splits use a translated rectangle. For addition translate the sum.
                origin=(lambda x:(x+z)&m.m) if name.startswith('add') else (lambda x:x^z)
                a0,a1,aa=origin(xx),origin(yy),origin(op(xx,yy))
                v0,v1,va=values(a0),values(a1),values(aa)
                if kind=='linear':
                    active=int(np.bitwise_or.reduce(np.asarray(va,np.uint64)^c)).bit_count()
                    def residue(x):
                        l,r=m.arcs(x,s,e);return l-r
                    rr=(residue(aa)-residue(a0)-residue(a1)+residue(z))&m.m
                    q=int(np.bitwise_or.reduce(rr))
                    mod=(q&-q).bit_length()-1 if q else n
                for j,(p,q,r) in enumerate(zip(v0,v1,va)):
                    v=c^p^q^r
                    while v:
                        i=v.bit_length()-1
                        if i not in piv:
                            piv[i]=v;witnesses.append(j);break
                        v^=piv[i]
                    if len(piv)==D:break
                out.append(dict(n=n,basis=name,private=[len(A),len(B)],start=s,meet=e,feature=kind,
                    columns=D,rank=len(piv),samples=samples,origin=int(z[0]),last_pivot_index=max(witnesses,default=-1),
                    active_lower=active if kind=='linear' else None,modular_upper=mod if kind=='linear' else None))
    return out
if __name__=='__main__':
    args=argparse.ArgumentParser();args.add_argument('n',type=int,nargs='+');args.add_argument('--deep',action='store_true');p=args.parse_args()
    for n in p.n:
        t=time.perf_counter();r=run(n,p.deep);dump(f'splits{n}.jsonl',r);print(n,len(r),round(time.perf_counter()-t,2),flush=True)
