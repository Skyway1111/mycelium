from common import *
import sys,itertools
sys.path.append(str(ROOT.parent/'xsetseed_astra_way1'/'mathdeps'))
from flint import nmod_mat,nmod_poly
def primary(m):
    n=m.n; P=nmod_mat([[(c>>i)&1 for c in m.cols] for i in range(n)],2).charpoly()
    factors=P.factor()[1]
    cols=m.cols
    def test(poly):
        bits=sum(int(v)<<j for j,v in enumerate(poly.coeffs()))
        def at(x):
            s=0
            for j in range(bits.bit_length()):
                if bits>>j&1:s^=x
                x=apply(cols,x)
            return s
        return bits,kernel([at(1<<j) for j in range(n)])
    opts=[]
    # Direct sums of whole primary components.
    for select in itertools.product([False,True],repeat=len(factors)):
        if not any(select) or all(select):continue
        poly=nmod_poly([1],2)
        for flag,(f,e) in zip(select,factors):
            if flag:poly*=f**e
        opts.append(test(poly))
    if not opts: opts=[test(f) for f,e in factors if e>1]
    opts=[(abs(len(V)-n/2),len(V),q,V) for q,V in opts if 0<len(V)<n]
    if not opts:return str(P),[(str(f),e) for f,e in factors],None,[]
    _,_,q,V=min(opts);assert all(len(span(V+[apply(cols,v)]))==len(V) for v in V)
    return str(P),[(str(f),e) for f,e in factors],q,V
def run(n):
    m=Model(n);P,fac,q,V=primary(m);prng=np.random.default_rng(983+n);rng=random.Random(n+783)
    result=dict(n=n,charpoly=P,factors=fac,annihilator=q,basis=V,mixed=[])
    if V:
        B=complement(n,V,rng);tab1=tables(V);tab2=tables(B)
        for start,meet in [(5,0),(8,3),(3,8),(4,9),(0,5),(2,7)]:
            x=mat(tab1,prng.bit_generator.random_raw(300)&((1<<len(V))-1))
            y=mat(tab2,prng.bit_generator.random_raw(300)&((1<<len(B))-1))
            z=prng.bit_generator.random_raw(1)&m.m
            def residual(w):
                l,r=m.arcs(w,start,meet);return l^r
            r=residual(z)^residual(x^z)^residual(y^z)^residual(x^y^z)
            result['mixed'].append([start,meet,len(span(map(int,r)))])
    act=[]
    for name,V in adapted(m):
        if not name.startswith('joint'):continue
        tab=tables(V);delta=mat(tab,prng.bit_generator.random_raw(1024)&((1<<len(V))-1))
        z=prng.bit_generator.random_raw(1024)&m.m
        def pair(x):
            L=mat(m.bt,x)^m.target; R=x
            for op in (None,lambda v:v*pow(K2,-1,1<<n)&m.m,lambda v:unshift(v,m.b,n),lambda v:v*pow(K1,-1,1<<n)&m.m,lambda v:unshift(v,m.a,n)):
                if op:L,R=op(L),op(R)
                yield L,R
        stages=[]
        for (l,r),(l2,r2) in zip(pair(z),pair(z^delta)):
            stages.append([int(np.bitwise_or.reduce(l^l2)),int(np.bitwise_or.reduce(r^r2))])
        act.append(dict(basis=name,dimension=len(V),directions=V,activity_masks=stages))
    result['activity']=act
    return result
if __name__=='__main__':dump('primary_activity.jsonl',[run(n) for n in [*range(12,25),64]])
