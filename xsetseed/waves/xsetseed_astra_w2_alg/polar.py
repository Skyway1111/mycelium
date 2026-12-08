"""Exact degree-2 elimination, accelerating independence tests with polarization."""
import sys,time,random,json
from collections import Counter
from mq import *

def polar(c,eq):
    N=c.f+len(c.gates); cnt=c.cnt.copy(); rng=random.Random(229134); stages=[]
    while True:
        sub=linear_basis(eq)
        if 0 in sub:return True,stages,cnt
        cols=len(c.gates)+32;words=(cols+63)//64; U=[0];V=[0]
        for j in range(1,N+1):
            U.append(rng.getrandbits(cols));V.append(rng.getrandbits(cols))
        def project(x,arr):
            cnt['projection_word_xors']+=words*(x&~1).bit_count()
            return total(arr[k] for k in nonzero(x&~1))
        for k,v in sub.items():U[k]=project(v,U);V[k]=project(v,V)
        piv={};deps=[]
        for j,(a,b,z) in enumerate(c.gates):
            q=(project(a,U)&project(b,V))^(project(a,V)&project(b,U));tags=1<<j
            cnt['polar_word_logic']+=3*words
            while q:
                i=q.bit_length()-1
                if i not in piv:piv[i]=(q,tags);break
                p,w=piv[i];q^=p;tags^=w;cnt['elim_row_xors']+=1
                cnt['elim_word_xors']+=((p.bit_length()+63)//64)+((w.bit_length()+63)//64)
            if not q:deps.append(tags)
        def red(x):
            v=x
            for i in nonzero(x):
                if i in sub:v^=(1<<i)^sub[i]
            return v
        residual={};linear=[]
        for tags in deps:
            q=set();z=0
            for j in nonzero(tags):
                a,b,w=c.gates[j];z^=red(w);aa,bb=red(a),red(b)
                for i in nonzero(aa):
                    for k in nonzero(bb):
                        cnt['exact_pair_products']+=1
                        if i==0 or k==0 or i==k:z^=1<<max(i,k)
                        else:q.symmetric_difference_update([max(i,k)*(N+1)+min(i,k)])
            while q:
                k=max(q)
                if k not in residual:residual[k]=(q,z);break
                bb,l=residual[k];cnt['exact_row_xors']+=1;q^=bb;z^=l
            if not q and z:linear.append(z)
        stages.append(dict(free_after_linear=N-len(sub),projection_rank=len(piv),exact_quadratic_rank=len(piv)+len(residual),new_linear_rows=len(linear)))
        if not linear:return False,stages,cnt
        eq=eq+linear

if __name__=='__main__':
    import mq
    mq.xl=polar
    print(json.dumps(mq.run(int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),sys.argv[4],len(sys.argv)>5)))
