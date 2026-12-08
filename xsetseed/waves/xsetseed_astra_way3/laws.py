import itertools
import json
import math
from collections import Counter, defaultdict
from fractions import Fraction as F
from functools import cache
from pathlib import Path
from matrices import rank, tri_rank


def injections(n,k):
    return math.prod((1<<n)-(1<<i) for i in range(k))


@cache
def gauss(n,k):
    return injections(n,k)//injections(k,k) if 0<=k<=n else 0


def null_dist(n,q):
    moments = [F((1<<(k*(n-q)))*gauss(q,k),injections(n,k)) for k in range(n+1)]
    result = [F(0)]*(n+1)
    for k in reversed(range(n+1)):
        result[k] = moments[k]-sum(gauss(d,k)*result[d] for d in range(k+1,n+1))
    assert sum(result)==1 and min(result)>=0
    return result


def triangular_dist(n):
    states = {(0,0):1}
    for i in range(n):
        m = n-i
        nxt = defaultdict(int)
        for (r,dist),count in states.items():
            reduced,rem = divmod(count*((1<<r)-1),(1<<m)-1)
            assert rem==0
            for u,weight in ((r-1,reduced),(r,count-reduced)):
                if not weight:
                    continue
                pre = 1<<(i+1+u)
                nxt[u,dist] += weight*(pre-(1<<i))
                nxt[u+1,dist+1] += weight*((1<<n)-pre)
        states={k:v for k,v in nxt.items() if v}
    assert all(r==0 for r,d in states) and sum(states.values())==injections(n,n)
    return [states.get((0,k),0) for k in range(n+1)]


def cross_counts(n,k,seen_outputs=None):
    m=n-k
    N=injections(n,n)
    h=k if seen_outputs is None else seen_outputs
    joint=[[gauss(k,a)*gauss(m,b)*injections(h,a)*injections(n-h,b)*(N//injections(n,a+b))
            for b in range(m+1)] for a in range(k+1)]
    for b in range(m+1):
        for a in reversed(range(k+1)):
            joint[a][b]-=sum(gauss(z,a)*joint[z][b] for z in range(a+1,k+1))
    for a in range(k+1):
        for b in reversed(range(m+1)):
            joint[a][b]-=sum(gauss(z,b)*joint[a][z] for z in range(b+1,m+1))
    assert sum(map(sum,joint))==N and min(map(min,joint))>=0
    return joint


def iid_null_dist(m):
    return [F(gauss(m,k)*injections(m,m-k),1<<(m*m)) for k in range(m+1)]


def gl_matrices(n):
    return (B for B in itertools.product(range(1<<n), repeat=n) if rank(B)==n)


def all_spaces(n):
    seen = {frozenset([0])}
    for i in range(n):
        v = 1<<i
        new = set()
        for U in seen:
            for a in range(v):
                coset = frozenset(x^a^v for x in U)
                new.add(U|coset)
        seen |= new
    return seen


def hamming_dist(n, outside):
    # Counts for nearest support pattern. Each row has a mask of prescribed zeros.
    counts = [0]*(n*n+1)
    for U in all_spaces(n):
        codim=n-(len(U).bit_length()-1)
        mu=(-1)**codim << (codim*(codim-1)//2)
        poly=[1]
        for fixed in outside:
            row=Counter((x&fixed).bit_count() for x in U)
            new=[0]*(len(poly)+max(row))
            for i,w in enumerate(poly):
                for j,v in row.items():
                    new[i+j]+=w*v
            poly=new
        for i,w in enumerate(poly):
            counts[i]+=mu*w
    return counts


def quick():
    n=4
    tri,shift,rot,ham = (Counter() for _ in range(4))
    cross=Counter()
    serial=[Counter() for _ in range(n+1)]
    for B in gl_matrices(n):
        a=2-rank(x>>2 for x in B[:2])
        b=2-rank(x&3 for x in B[2:])
        cross[a,b]+=1
        for k in range(n+1):
            h=n-k
            u=k-rank(x&((1<<k)-1) for x in B[h:])
            v=h-rank(x>>k for x in B[:h])
            serial[k][u,v]+=1
        tri[tri_rank(B)] += 1
        shift[n-rank(b^(1<<(i-1) if i else 0) for i,b in enumerate(B))] += 1
        rot[n-rank(b^(1<<((i-1)%n)) for i,b in enumerate(B))] += 1
        ham[sum((b>>(i+1)).bit_count() for i,b in enumerate(B))] += 1
    N=injections(n,n)
    for k in range(n+1):
        cc=cross_counts(n,k,n-k)
        assert all(v==serial[k][a,b] for a,row in enumerate(cc) for b,v in enumerate(row))
    cc=cross_counts(n,2)
    assert all(v==cross[a,b] for a,row in enumerate(cc) for b,v in enumerate(row))
    assert triangular_dist(n)==[tri[k] for k in range(n+1)]
    for q,vals in ((n,rot),(n-1,shift)):
        assert null_dist(n,q)==[F(vals[k],N) for k in range(n+1)]
    outside=[((1<<n)-1)&(-1<<(i+1)) for i in range(n)]
    assert hamming_dist(n,outside)==[ham[k] for k in range(n*n+1)]
    n=3
    for B in gl_matrices(n):
        free=[(i,j) for i in range(n) for j in range(i+1)]
        answers=[]
        for bits in range(1<<len(free)):
            rows=list(B)
            for z,(i,j) in enumerate(free):
                if bits>>z&1: rows[i]^=1<<j
            answers.append(rank(rows))
        assert tri_rank(B)==min(answers)


def main():
    quick()
    n=64
    t = triangular_dist(n)
    rot = null_dist(n,n)
    N=injections(n,n)
    pi=F(N,1<<(n*n))
    f=iid_null_dist(32)
    def cut_bound(d):
        return sum(x*y for i,x in enumerate(f) for j,y in enumerate(f) if i+j>=d)/pi
    data=dict(gl_size=str(N),p_gl=float(pi),tri_counts=[str(z) for z in t],
              tri_probs=[float(F(v,N)) for v in t],tri_mean=float(F(sum(i*v for i,v in enumerate(t)),N)),
              rot_null_probs=[float(z) for z in rot],best_rot_rank_le54_union=float(64*sum(rot[10:])),
              middle=dict(one_le55=float(cut_bound(9)),one_lt55=float(cut_bound(10)),
                          any_le55=float(33*cut_bound(9)),any_lt55=float(33*cut_bound(10))),
              corners={})
    joint=cross_counts(n,32)
    deficiency=[sum(joint[a][d-a] for a in range(33) if 0<=d-a<=32) for d in range(n+1)]
    data['midpoint_deficiency_counts']=[str(v) for v in deficiency]
    data['exact_one_le55']=float(F(sum(deficiency[9:]),N))
    data['exact_one_lt55']=float(F(sum(deficiency[10:]),N))
    data['union33_le55']=33*data['exact_one_le55']
    data['union33_lt55']=33*data['exact_one_lt55']
    serial_tail=[0]*(n+1)
    for k in range(33):
        D=cross_counts(n,k,n-k)
        choices=(1 if k==32 else 2)*math.comb(n,k)**2
        for a,row in enumerate(D):
            for b,v in enumerate(row):
                serial_tail[a+b]+=choices*v
    data['all_bit_orders_union']={d:min(1.,float(F(sum(serial_tail[d:]),N))) for d in range(9,22)}
    iid=iid_null_dist(n)
    data['band_rank_floors_99pct']={}
    for w in (0,1,2,4,8,16):
        bits=n*(2*w+1)-w*(w+1)
        for d in range(n+1):
            fail=(1<<bits)*sum(iid[d:])/pi
            if fail<F(1,100):
                data['band_rank_floors_99pct'][w]=dict(floor=n-d+1,p_failure_upper=float(fail))
                break
    for k in range(4,33):
        choose=math.comb(n,k)
        data['corners'][k] = {name:min(1.,float(F(num,1<<exp)/pi)) for name,num,exp in [
            ('zero_square',choose**2,k*k),('identity',choose**2*math.factorial(k),k*k),
            ('unit_lower',math.perm(n,k)**2,k*(k+1)//2)]}
    Path('laws.json').write_text(json.dumps(data,indent=1)+'\n')


if __name__=='__main__':
    main()
