"""Exact spectral and cost certificates for the finite quotient graphs."""
import json
from fractions import Fraction as F
from pathlib import Path

def positive_definite(A):
    # Fraction-free elimination. A symmetric matrix is positive definite iff
    # every leading principal determinant is positive.
    A=[list(row) for row in A]
    previous=1
    for k in range(len(A)):
        pivot=A[k][k]
        if pivot<=0:return False
        for i in range(k+1,len(A)):
            for j in range(k+1,i+1):
                val,rem=divmod(pivot*A[i][j]-A[i][k]*A[k][j],previous)
                assert rem==0
                A[i][j]=A[j][i]=val
        previous=pivot
    return True

def gap(path,gap):
    parts=path.read_text().splitlines()
    nx,ny,*denom=map(int,parts[0].split())
    denom=denom[0]**2 if denom else 2**20
    W=[list(map(int,s.split())) for s in parts[1:]]
    C=[[W[i][j]+W[j][i] for j in range(ny)] for i in range(ny)]
    # Gap relative to the uniform short-side variance. Form the integer
    # Laplacian minus the requested multiple of the projection off constants.
    A=[[((sum(C[i]) if i==j else 0)-C[i][j])*ny**2*gap.denominator
        -gap.numerator*nx*denom*(ny*(i==j)-1) for j in range(ny-1)] for i in range(ny-1)]
    assert positive_definite(A)

def transport(n,r):
    from math import lcm
    if n==24:
        from collections import Counter
        from struct import iter_unpack
        from zlib import decompress
        ny=64;Q=16384
        patterns=Counter(mask for mask, in iter_unpack('<Q',Path('patterns_24.bin').read_bytes()))
        packed=iter_unpack('<H',decompress(Path('coupling_24.zlib').read_bytes()))
        def entries():
            for mask in sorted(patterns):
                w=patterns[mask]
                yield mask,w,[next(packed)[0] if mask>>j&1 else 0 for j in range(ny)]
            assert next(packed,None) is None
    else:
        pattern_file=Path(f'patterns_{n}.txt')
        patterns=dict(tuple(map(int,line.split())) for line in pattern_file.read_text().splitlines())
        lines=Path(f'coupling_{n}.txt').read_text().splitlines()
        Q=int(lines[0]);ny=16
        def entries():
            for line in lines[1:]:
                mask,w,*mass=map(int,line.split())
                yield mask,w,mass
    nx=sum(patterns.values());scale=lcm(*patterns.values())
    C=[[0]*ny for _ in range(ny)]
    sums=[0]*ny
    for mask,w,mass in entries():
        assert patterns.pop(mask)==w and len(mass)==ny and min(mass)>=0
        assert sum(mass)==Q*w and all(not a or mask>>j&1 for j,a in enumerate(mass))
        support=[(i,a) for i,a in enumerate(mass) if a]
        factor=scale//w
        for k,(i,a) in enumerate(support):
            sums[i]+=a
            row=C[i];weighted=a*factor
            for j,b in support[k:]:row[j]+=weighted*b
    assert not patterns and all(v==Q*nx//ny for v in sums)
    # Positive definiteness of r^2 I minus the centered covariance.
    A=[[r.numerator**2*(nx*Q**2*scale)*ny*(i==j)
        +r.denominator**2*(nx*Q**2*scale-ny**2*C[min(i,j)][max(i,j)])
        for j in range(ny)] for i in range(ny)]
    assert positive_definite(A)


def verify():
    for case in map(json.loads,Path('quotient_results.jsonl').read_text().splitlines()):
        n=case['n'];nx=case['long_keys'];ny=case['short_keys'];D=F(case['edges'],nx*ny)
        g=F(9,20)
        gap(Path(f'quotient_weights_{n}.txt'),g)
        for m in range(2,ny+1):
            if ny%m:continue
            L=max(D*m,1+2*g*(1-F(1,m)))
            assert L**4>=m
        ans=dict(n=n,density=str(D),balanced_hash_gap=str(g))
        if n in (16,20,24,28):
            r={16:F(51,100),20:F(3,5),24:F(7,25),28:F(31,100)}[n]
            if n in (16,20,24):
                transport(n,r)
            else:
                gap(Path(f'raw_weights_{n}.txt'),1-r**2)
            # For multiplicity the endpoint threshold is monotone. Use rational
            # interval arithmetic throughout, including the cube-root endpoint.
            B=next(F(i,1000) for i in range(1000,2001) if F(i,1000)**3*D>=1)
            assert r < (B**2+B+1)/(B**3+B**2+B+1)
            ans.update(correlation_upper=str(r),max_relevant_load=str(B),multiplicity_optimum='1')
            if n in (24,28):
                # (L^2+L-1)/((2L-1)(L^2+L+1)) is decreasing on [1,infinity).
                # A direct integer-polynomial certificate avoids any monotonicity assumption.
                # For L=1+h, numerator minus r times denominator has coefficients below.
                coeff=[1-3*r,3-9*r,1-7*r,-2*r]
                h=B-1
                assert coeff[2]<0 and coeff[3]<0 and coeff[0]>=0
                assert sum(c*h**j for j,c in enumerate(coeff))>=0
                ans['union_optimum']='1'
        print(json.dumps(ans))
if __name__=='__main__': verify()
