"""Spectral cutting planes for the three-site periodic flow. Check uses rational LDL."""
from fractions import Fraction as Q
from itertools import product
from math import lcm
import json
import sys
import numpy as np
from flow import model, comparisons, repair, check
from structural import HERE

def search(s,t,L):
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix, vstack
    E,eq,b,mat=model(s,t,L);n=1<<L;P=lcm(len(s),len(t));N=len(E)
    Hs=np.array(comparisons(L),float);z=len(Hs)
    index=np.array([[[1-2*((m&x).bit_count()%2) for m in range(1,n)] for x in range(n)]])[0]
    X=[];Y=[];ids=[]
    for h in range(P):
        idx=[i for i,(a,_,x,y) in enumerate(E) if a[0]==h];ids.append(idx)
        X.append(np.array([index[E[i][2]] for i in idx]));Y.append(np.array([index[E[i][3]] for i in idx]))
        for x in range(n):
            for y in range(x+1,n):
                d={i:1 if E[i][2:]==(x,y) else -1 for i in idx if E[i][2:] in [(x,y),(y,x)]}
                if d:eq.append(d);b.append(0)
    rows=len(eq)
    for h in range(P):eq.append({N+h*z+j:1 for j in range(z)});b.append(1)
    num=N+P*z+1;ub=[];target=.028;average=None
    equal=mat(eq,num);rhs=np.array(b,float)
    # Warm start using diagonal Walsh penalties.
    def cut(h,v,sign):
        row=np.zeros(num);row[ids[h]]=sign*(X[h]@v)*(Y[h]@v)
        row[N+h*z:N+(h+1)*z]=-Hs@(v*v);row[-1]=1
        return csr_matrix(row[None,:])
    for h,m,sign in product(range(P),range(n-1),(-1,1)):
        ub.append(cut(h,np.eye(n-1)[m],sign))
    for it in range(230):
        c=np.zeros(num);c[-1]=-1
        result=linprog(c,A_eq=equal,b_eq=rhs,A_ub=vstack(ub),b_ub=np.zeros(len(ub)),
                    bounds=[(0,None)]*(num-1)+[(-1,target)],method='highs')
        assert result.success
        x=result.x;worst=1
        for h in range(P):
            B=(X[h].T*x[ids[h]])@Y[h]
            H=np.diag(x[N+h*z:N+(h+1)*z]@Hs)
            for sign in (-1,1):
                vals,vecs=np.linalg.eigh(H-sign*B);worst=min(worst,vals.min())
                for v in vecs[:,vals<target/2].T:ub.append(cut(h,v,sign))
        average=x.copy() if average is None else .92*average+.08*x
        avgmargin=min(np.linalg.eigvalsh(np.diag(average[N+h*z:N+(h+1)*z]@Hs)+sign*((X[h].T*average[ids[h]])@Y[h])).min()
                      for h in range(P) for sign in (-1,1))
        if avgmargin>worst:worst=avgmargin;x=average
        if it%12==0:print(s,t,L,it,round(worst,5),len(ub),flush=True)
        if worst>0.0001:
            weights=repair(x[:N],eq[:rows],b[:rows])
            mix=[]
            for h in range(P):
                vals=[Q(round(v*2**35),2**35) for v in x[N+h*z:N+(h+1)*z]]
                mix.append([str(v/sum(vals)) for v in vals])
            path=HERE/f'flow-{s}-{t}-{L}.json'
            path.write_text(json.dumps(dict(s=s,t=t,L=L,edges=[[i,str(w)] for i,w in sorted(weights.items()) if w],
                                           mix=mix,psd=True),separators=(',',':'))+'\n')
            print('certified',check(path),flush=True);return
        if result.x[-1]<0:print('infeasible at',x[-1]);return
    print('iteration limit')

if __name__=='__main__':search('01','001',3)
