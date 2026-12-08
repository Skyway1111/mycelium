"""Certify the fractional multiplicity-cover optimum via a balanced true-edge coupling."""
from fractions import Fraction as F
from math import isqrt
import json
import numpy as np
from geometry import inverse

TRIG=1<<15
WEIGHT=1<<29
ENTRY=1<<21

def cos_intervals(m):
    scale=1<<48
    if m==2: return [(scale,scale),(-scale,-scale)]
    old=cos_intervals(m//2)
    out=[]
    for j in range(m):
        lo,hi=old[j%(m//2)]
        a=isqrt((scale+lo)*scale//2)
        b=isqrt((scale+hi)*scale//2)+1
        if m//4<j<3*m//4: a,b=-b,-a
        if j in (m//4,3*m//4): a=b=0
        out.append((max(-scale,a),min(scale,b)))
    return out

def certificate(r):
    m=1<<r; h=m//2; z=np.arange(m)
    raw=np.zeros((h,h,m,m),dtype=np.int64)
    for g in range(h):
        for e in range(h):
            for a in range(m):
                raw[g,e,a,((z^g)-(((z+a)%m)^e))%m]=1
    totals=raw.sum(axis=(2,3));assert (totals==totals.T).all()
    system=(totals+np.diag(totals.sum(axis=1))).tolist()
    u=list(map(sum,inverse(system)))
    w=[[a+b for b in u] for a in u]
    cap=h*m*m*max(u)
    assert min(u)>0 and cap<=5
    assert all(sum(t*int(n) for t,n in zip(row,ns))==1 for row,ns in zip(w,totals))
    # Integer tables certified against half-angle intervals. Every real or imaginary entry errs by <=1/TRIG.
    scale=1<<48; cos=[]
    for lo,hi in cos_intervals(m):
        v=round(F((lo+hi)*TRIG,2*scale))
        assert max(abs(v*scale-lo*TRIG),abs(v*scale-hi*TRIG))<=scale
        cos.append(v)
    idx=np.outer(z,z)%m
    c=np.array(cos)[idx];s=np.array(cos)[(m//4-idx)%m]
    re=np.empty((m,m,h,h),dtype=np.int64); im=np.empty_like(re)
    denom=TRIG**2*(WEIGHT//ENTRY)
    for g in range(h):
        for e in range(h):
            weight=round(w[g][e]*WEIGHT)
            k=raw[g,e]
            # Stochastic rows bound every numerator product, but also check int64 capacity explicitly.
            assert 2*TRIG**2*int(totals[g,e])*weight<2**62
            re[:,:,g,e]=((c@k@c.T-s@k@s.T)*weight)//denom
            im[:,:,g,e]=((s@k@c.T+c@k@s.T)*weight)//denom
    re[0,0]-=ENTRY//h
    signs=(-1)**np.arange(h)
    re[h,h]-=np.outer(signs,signs)*(ENTRY//h)
    assert max(abs(re).max(),abs(im).max())<=2*ENTRY
    assert 8*h*(2*ENTRY)**2<2**62
    # Hermitian fixed-point powers bound each nonconstant Fourier block. A rounded
    # square is within 2h/ENTRY in spectral norm, by its row and column sums.
    error=F(4,TRIG)+F(2*h*m*m,WEIGHT)+F(2*h,ENTRY)
    round_error=F(2*h,ENTRY)
    limit=F(1); depth=0
    def hermitian(a,b):
        return np.triu(a)+np.triu(a,1).swapaxes(-1,-2),np.triu(b,1)-np.triu(b,1).swapaxes(-1,-2)
    re,im=hermitian(((8*re)//3).reshape(-1,h,h),((8*im)//3).reshape(-1,h,h))
    while len(re):
        u,v=abs(re),abs(im)
        twice_row=(2*np.maximum(u,v)+np.minimum(u,v)).sum(axis=2).max(axis=1)
        remaining=twice_row>int(2*ENTRY*limit)
        re,im=re[remaining],im[remaining]
        if not len(re): break
        assert depth<8 and 2*h*max(int(abs(re).max()),int(abs(im).max()))**2<2**62
        re,im=hermitian((re@re-im@im)//ENTRY,(re@im+im@re)//ENTRY)
        limit=limit**2-round_error
        # Round down to keep the certificate small.
        limit=F(int(limit*ENTRY),ENTRY)
        assert limit>0
        depth+=1
    rho=F(3,8)*(1+round_error)+error
    assert rho<F(189,500)
    density=F(2*int(totals.sum()),h*h*m*m)
    # Check the decreasing threshold at a rational upper bound for density^(-1/3).
    maxload=next(F(j,1000) for j in range(1000,2500) if density*F(j,1000)**3>=1)
    threshold=(maxload**2+maxload+1)*(2*maxload-1)/(2*maxload**3)
    assert 1/(1-rho)-1/cap<=threshold
    return dict(r=r,edge_density_cap=str(cap),conditional_correlation_upper=str(rho),
                max_squarings=depth,multiplicity_optimum="1/2",union_optimum="1/2")

if __name__=='__main__':
    # With K<=5, rho<=13/25, for t=(xy)^(1/8)>=5^(-1/3), t>=7/12.
    # (t-t^4)/(1-t^4)=(t+t^2+t^3)/(1+t+t^2+t^3), increasing.
    t=F(7,12)
    assert 5*t**3<1 and (t+t*t+t**3)/(1+t+t*t+t**3)>F(13,25)
    for r in range(2,7): print(json.dumps(certificate(r)),flush=True)
