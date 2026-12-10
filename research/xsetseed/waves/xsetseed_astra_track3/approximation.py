from common import *
from scipy.optimize import linprog
from scipy.linalg import qr
from flint import fmpq_mat
from fractions import Fraction

def certify_farkas(A,b):
    # Ax>=b, x free. Produce y>=0 with yA=0, yb=1.
    C=np.vstack([A.T,b]); rhs=[0]*(len(C)-1)+[1]
    opt=linprog(np.zeros(A.shape[0]),A_eq=C,b_eq=rhs)
    assert opt.success
    idx=np.flatnonzero(opt.x>1e-8)
    D=C[:,idx]
    pivot=qr(D.T.astype(float),pivoting=True,mode='economic')[2][:len(idx)]
    v=fmpq_mat(D[pivot].tolist()).solve(fmpq_mat([[rhs[i]] for i in pivot]))
    assert fmpq_mat(D.tolist())*v==fmpq_mat([[i] for i in rhs]) and min(v.entries())>0
    return [[int(i),str(y)] for i,y in zip(idx,v.entries())]

def run():
    n=8;N=1<<n;m=Mixer(n);u=np.arange(N,dtype=U);s=syndrome(m,u,rows(n))
    obs={'paired_low':(m.mix(u)^m.mix((u+m.g)&m.mask))&1,'dense_row':s&1,
         'c4':((s^s[N//3])&15)==0,'c16':s==s[N//3]}
    old=json.load(open('domains.json'))[0]['observables']
    v=np.arange(N,dtype=np.uint32);H=1-2*(np.bitwise_count(v[:,None]&v)&1).astype(np.int64)
    out={}
    for name,raw in obs.items():
        y=1-2*raw.astype(np.int64); scale=10**7; real=[]; rat={}
        for d in range(9):
            V=H[:,wt(n)<=d]; cols=V.shape[1]
            A=np.r_[V,-V];b=np.r_[y,-y]
            opt=linprog([0]*cols+[1],A_ub=np.c_[A,-np.ones(2*N)],b_ub=b,bounds=(None,None))
            w=np.rint(opt.x[:-1]*scale).astype(np.int64)
            err=int(max(abs(V@w-y*scale)))
            vdual=opt.ineqlin.marginals[:N]-opt.ineqlin.marginals[N:]
            dv=np.rint(vdual*scale).astype(np.int64)
            dv=N*dv-V@(V.T@dv)
            den=int(np.abs(dv).sum()); lower=Fraction(abs(int(y@dv)),den) if den else Fraction(0)
            upper=Fraction(err,scale)
            real.append([d,str(lower),str(upper)])
            if upper<=Fraction(1,3): break
            assert lower>Fraction(1,3)
        threshold=old[name]['threshold']['degree']
        for d in range(threshold,9):
            V=H[:,wt(n)<=d];z=np.zeros_like(V)
            # Factor of three clears the denominator of the requested 1/3 error.
            A=np.block([[z,V],[3*V,(1-3*y[:,None])*V],[-3*V,(1+3*y[:,None])*V]])
            b=np.array([1]*N+[0]*(2*N),dtype=np.int64)
            # A solution with all slacks positive can be rounded and checked directly.
            opt=linprog(np.zeros(A.shape[1]),A_ub=-A,b_ub=-np.ones(3*N),bounds=(None,None))
            if opt.success:
                ints=np.rint(opt.x*scale).astype(np.int64)
                assert min(A@ints)>0
                rat['degree']=d;rat['scaled_integer_p_q']=ints.tolist();break
            rat['exclusion_'+str(d)]=certify_farkas(A,b)
        out[name]=dict(real_degree=real[-1][0],uniform_error_bounds=real,positive_denominator=rat)
        print(name,real[-1][0],rat['degree'],flush=True)
    save('approximation',out)
if __name__=='__main__':run()

