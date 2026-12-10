"""Mixed-integer exact formulation. XOR gates and constant products use linear integer constraints."""
import argparse,json,time
import z3
from model import K1,K2,G,parameters,dense,pair,project

def solve(n,trial,radix_bits,cap):
    mask,a,b=parameters(n); rows,seed=dense(n,trial);s=z3.SolverFor('QF_LIA')
    x,y=pair(seed,n)[-2:];t=project(x|y<<n,rows)
    def bits(name):
        v=[z3.Int(f'{name}{j}') for j in range(n)]
        for z in v:s.add(z>=0,z<=1)
        return v
    def xs(v,h,name):
        out=bits(name)
        for i in range(n):
            if i+h>=n:s.add(out[i]==v[i])
            else:
                l,r=v[i],v[i+h];z=out[i]
                s.add(z<=l+r,z>=l-r,z>=r-l,z<=2-l-r)
        return out
    def limbs(v):
        return [sum(z*(1<<j) for j,z in enumerate(v[i:i+radix_bits])) for i in range(0,n,radix_bits)]
    def mul(v,k,add,name):
        out=bits(name);src=limbs(v);dst=limbs(out);carry=0;R=1<<radix_bits
        for j,y in enumerate(dst):
            c=z3.Int(f'{name}_c{j}')
            # The last radix is truncated to the actual word width.
            rem=min(radix_bits,n-j*radix_bits)
            digit=lambda w,i:(w>>(i*radix_bits))&(R-1)
            z=carry+digit(add,j)+sum(digit(k,i)*src[j-i] for i in range(j+1))
            s.add(z==y+(1<<rem)*c,c>=0,c<=(j+2)*R*R)
            carry=c
        return out
    def branch(v,name):
        y=mul(xs(v,a,name+'v'),K1,0,name+'y')
        return mul(xs(y,b,name+'w'),K2,0,name+'x')
    u=bits('u');h=mul(u,1,G&mask,'h')
    out=branch(u,'l')+branch(h,'r')
    for i,row in enumerate(rows):
        v=z3.Int(f'p{i}');s.add(sum(z for j,z in enumerate(out) if row>>j&1)==2*v+(t>>i&1))
    start=time.monotonic();s.set(timeout=int(1000*cap));status=str(s.check())
    ans=None
    if status=='sat':
        mod=s.model();ans=sum(mod[z].as_long()<<i for i,z in enumerate(u))
        x,y=pair(ans,n)[-2:];assert project(x|y<<n,rows)==t
    return dict(n=n,radix_bits=radix_bits,status=status,first_solution=ans,seconds=time.monotonic()-start,stats=dict(list(s.statistics())))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('n',type=int);p.add_argument('cap',type=float);p.add_argument('--radix-bits',type=int,default=4)
    a=p.parse_args();print(json.dumps(solve(a.n,0,a.radix_bits,a.cap)))
