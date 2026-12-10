"""Search stationary block laws through an exact carry/history flow formulation."""
from fractions import Fraction as Q
from itertools import product, permutations
from math import lcm
from collections import defaultdict
import argparse
import json
import numpy as np
from structural import HERE
from block_laws import FAMILIES


def arcs(s,t,L):
    P=lcm(len(s),len(t)); n=1<<L; short=(n>>1)-1
    edges=[]
    for phase in range(P):
        for u,v,c in product(range(n//2),range(n//2),range(4)):
            for a,b in product(range(2),repeat=2):
                p=a+int(s[phase%len(s)])+(c&1);q=b+int(t[phase%len(t)])+(c>>1)
                x=u+((a^b)<<(L-1));y=v+(((p^q)&1)<<(L-1))
                edges.append(((phase,u,v,c),((phase+1)%P,x>>1,y>>1,(p>>1)+2*(q>>1)),x,y))
    return sorted(set(edges))


def model(s,t,L):
    from scipy.sparse import coo_matrix
    E=arcs(s,t,L);n=1<<L;P=lcm(len(s),len(t));N=len(E)
    nodes=sorted({v for a in E for v in a[:2]});index={a:i for i,a in enumerate(nodes)}
    eq=[];values=[]
    def row(terms,b=0):
        eq.append(terms);values.append(b)
    for a in nodes:row({})
    for j,(a,b,x,y) in enumerate(E):
        eq[index[a]][j]=eq[index[a]].get(j,0)+1
        eq[index[b]][j]=eq[index[b]].get(j,0)-1
    for phase in range(P):
        for side in (2,3):
            for word in range(n):
                row({i:1 for i,e in enumerate(E) if e[0][0]==phase and e[side]==word},Q(1,n))
    def matrix(rows,cols):
        i=[];j=[];v=[]
        for r,d in enumerate(rows):
            for k,x in d.items():
                if x:i.append(r);j.append(k);v.append(float(x))
        return coo_matrix((v,(i,j)),shape=(len(rows),cols)).tocsr()
    return E,eq,values,matrix


def comparisons(L):
    n=1<<L
    def noise(cols):
        levels=[]
        for s in range(1,n):
            weight=sum((c&s).bit_count()%2 for c in cols)
            if not weight:return
            levels.append(Q(3,5)**weight)
        return tuple(levels)
    h=set()
    from itertools import combinations
    for cols in combinations(range(1,n),L):
        v=noise(cols)
        if v:h.add(v)
    # The scalar comparator follows from the same two-level moment polynomial as Wave 22.
    h.add((Q(71,125) if L==2 else Q(257,500),)*(n-1))
    return sorted(h)


def repair(vec,eq,b):
    active=np.flatnonzero(vec>1e-9)
    rr=[{int(k):Q(val) for k,val in a.items() if k in alive} for alive in [set(active)] for a in eq]
    piv={}
    for r,z in zip(rr,b):
        z=Q(z)
        while r:
            k=min(r)
            if k not in piv:
                d=r.pop(k);piv[k]=({i:-v/d for i,v in r.items()},z/d);break
            d=r.pop(k);a,bb=piv[k];z-=d*bb
            for i,v in a.items():
                value=r.get(i,0)+d*v
                if value:r[i]=value
                else:r.pop(i,None)
        else:assert z==0
    out={int(i):Q(round(vec[i]*2**45),2**45) for i in active if i not in piv}
    for k in sorted(piv,reverse=True):
        a,b=piv[k];out[k]=b+sum(v*out[i] for i,v in a.items())
    assert min(out.values())>=0
    return out


def fit(s,t,L):
    from scipy.optimize import linprog
    E,eq,target,mat=model(s,t,L);N=len(E);n=1<<L;P=lcm(len(s),len(t));Hs=comparisons(L)
    num=N+P*(n-1)**2+P*len(Hs)+1; last=num-1
    def absolute(h,a,b):return N+(h*(n-1)+a-1)*(n-1)+b-1
    def choose(h,j):return N+P*(n-1)**2+h*len(Hs)+j
    ub=[];v=[]
    for h in range(P):
        eq.append({choose(h,j):1 for j in range(len(Hs))});target.append(1)
        edges=[(i,x,y) for i,(a,_,x,y) in enumerate(E) if a[0]==h]
        for a,b in product(range(1,n),repeat=2):
            terms={i:1-2*(((x&a).bit_count()+(y&b).bit_count())%2) for i,x,y in edges}
            for sig in (-1,1):
                ub.append({**{i:sig*c for i,c in terms.items()},absolute(h,a,b):-1});v.append(0)
        for a in range(1,n):
            for col in (False,True):
                bound={choose(h,j):-u[a-1] for j,u in enumerate(Hs)}
                bound.update({absolute(h,b,a) if col else absolute(h,a,b):1 for b in range(1,n)})
                bound[last]=1;ub.append(bound);v.append(0)
    c=np.zeros(num);c[-1]=-1
    lp=linprog(c,A_eq=mat(eq,num),b_eq=np.array(target,float),A_ub=mat(ub,num),b_ub=v,
               bounds=[(0,None)]*(num-1)+[(None,None)],method='highs')
    assert lp.success,lp.message
    print(s,t,L,'slack',lp.x[-1],'arcs',sum(lp.x[:N]>1e-9),flush=True)
    if lp.x[-1] < 1e-7:return
    # Exact repair of the conservation and marginal equalities. Non-basic free entries
    # get dyadic denominators. Pivot coefficients are then rationally determined.
    weights=repair(lp.x[:N],eq[:-P],target[:-P])
    mix=[]
    for h in range(P):
        vals=[max(Q(0),Q(round(lp.x[choose(h,j)]*2**32),2**32)) for j in range(len(Hs))]
        scale=sum(vals)
        mix.append([str(v/scale) for v in vals])
    path=HERE/f'flow-{s}-{t}-{L}.json'
    path.write_text(json.dumps({'s':s,'t':t,'L':L,'edges':[[i,str(w)] for i,w in sorted(weights.items()) if w],
                               'mix':mix},separators=(',',':'))+'\n')
    check(path)


def polynomial(n,lam):
    # Reduction to two values by the Lagrange equation is derived in REPORT.md.
    from math import comb
    def powpoly(a,k):
        p=np.array([1],dtype=object)
        for _ in range(k):p=np.convolve(p,a)
        return p
    l,d=lam.numerator,lam.denominator
    for k in range(1,n):
        def P(j):return np.array([n]+[k*comb(j,i) for i in range(1,j+1)],dtype=object)
        poly=n**3*d**4*powpoly(P(8),5)-powpoly(n*l*P(10)+(d-l)*powpoly(P(5),2),4)
        assert min(poly)>=0

def check(path):
    data=json.loads(path.read_text());s,t,L=[data[k] for k in ('s','t','L')]
    E=arcs(s,t,L);P=lcm(len(s),len(t));n=1<<L;Hs=comparisons(L)
    polynomial(n,Q(71,125) if L==2 else Q(257,500))
    balance=defaultdict(Q);K=[[[Q() for _ in range(n)] for _ in range(n)] for _ in range(P)]
    seen=set()
    for i,v in data['edges']:
        assert i not in seen;seen.add(i)
        a,b,x,y=E[i];w=Q(v);assert w>0
        balance[a]+=w;balance[b]-=w;K[a[0]][x][y]+=w
    assert not any(balance.values())
    least=1
    for h,law in enumerate(K):
        assert all(sum(row)==Q(1,n) for row in law) and all(sum(col)==Q(1,n) for col in zip(*law))
        mix=list(map(Q,data['mix'][h]));assert len(mix)==len(Hs) and min(mix)>=0 and sum(mix)==1
        U=[[sum((1-2*(((a&x).bit_count()+(b&y).bit_count())%2))*law[x][y] for x,y in product(range(n),repeat=2))
            for b in range(1,n)] for a in range(1,n)]
        diagonal=[sum(p*v[a] for p,v in zip(mix,Hs)) for a in range(n-1)]
        if data.get('psd'):
            assert U==list(map(list,zip(*U)))
            for sign in (-1,1):
                A=[[sign*u+(diagonal[i] if i==j else 0) for j,u in enumerate(row)] for i,row in enumerate(U)]
                for i in range(n-1):
                    a=A[i][i];assert a>0;least=min(least,a)
                    for j in range(i+1,n-1):
                        for k in range(i+1,n-1):A[j][k]-=A[j][i]*A[i][k]/a
        else:
            for a,diag in enumerate(diagonal):
                least=min(least,diag-max(sum(map(abs,U[a])),sum(abs(row[a]) for row in U)))
    assert least>=0
    return s,t,L,len(seen),least

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--search',action='store_true');o=p.parse_args()
    if o.search:
        for s,t in FAMILIES:
            for L in (2,3):fit(s,t,L)
    else:
        for f in sorted(HERE.glob('flow-*.json')):print(*check(f))
