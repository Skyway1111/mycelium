from collections import Counter
from functools import lru_cache
from itertools import combinations
from math import prod, log, log1p, ceil, exp, lgamma
from random import Random
from fractions import Fraction
import sys

K1, K2, G = 0xbf58476d1ce4e5b9, 0x94d049bb133111eb, 0x9e3779b97f4a7c15
def shifts(n): return (30*n+32)//64,(27*n+32)//64
def ax(x,s): return x^(x>>s)
def undo(x,s,n):
    while s<n:
        x=ax(x,s)
        s*=2
    return x
def registers(u,n):
    a,b=shifts(n); m=(1<<n)-1
    v=ax(u,a); y=K1*v&m; w=ax(y,b)
    return u,v,y,w,K2*w&m
@lru_cache(None)
def inverses(n):return pow(K1,-1,1<<n),pow(K2,-1,1<<n)
def invert(x,basis,n):
    a,b=shifts(n); N=1<<n; i1,i2=inverses(n)
    if basis==4: x=x*i2%N
    if basis>=3: x=undo(x,b,n)
    if basis>=2: x=x*i1%N
    if basis>=1: x=undo(x,a,n)
    return x
def rot(x,r,n):
    return ((x<<r)&((1<<n)-1)) | x>>(n-r)
def rank(vectors):
    piv={}
    for x in vectors:
        while x:
            i=x.bit_length()-1
            if i not in piv:
                piv[i]=x; break
            x^=piv[i]
    return len(piv)
def signed_carry(n,k,alpha,beta):
    if not (alpha or beta): return 1<<n
    size=max(alpha.bit_length(),beta.bit_length())
    states={0:1}
    for i in range(size):
        nxt=Counter(); keep=(1<<(size-i-1))-1
        for c,number in states.items():
            for x in (0,1):
                z=c+k*x
                sign=(x*(alpha>>i)^(z&1)*(beta>>i))&1
                nxt[z>>1&keep]+=number*(-1 if sign else 1)
        states=nxt
    return states[0]<<(n-size)
def floor_sum(n,m,a,b):
    answer=0
    while True:
        q,a=divmod(a,m); answer+=q*n*(n-1)//2
        q,b=divmod(b,m); answer+=q*n
        y=a*n+b
        if y<m: return answer
        n,b=divmod(y,m); a,m=m,a
def strip(start,length,k,N,limit):
    base=k*start
    return length-floor_sum(length,N,k,base+N-limit)+floor_sum(length,N,k,base)
def strip_list(length,k,N):
    def walk(s,l):
        count=strip(s,l,k,N,length)
        if count==l: yield from range(s,s+l)
        elif count:
            half=l//2
            yield from walk(s,half)
            yield from walk(s+half,l-half)
    return list(walk(0,length))
def rotation(n,r,limit=4096):
    N=1<<n; a,b=shifts(n); L=1<<(n-r); H=1<<r
    factors=[[strip(0,z,k,N,z) for z in (L,H)] for k in (K1,K2)]
    counts=list(map(prod,factors))
    ranks=[rank(ax(rot(1<<j,r,n),s)^rot(ax(1<<j,s),r,n) for j in range(n)) for s in (a,b)]
    successes=None
    if min(counts)<=limit:
        side=min(range(2),key=counts.__getitem__); k=(K1,K2)[side]
        ls,hs=(strip_list(z,k,N) for z in (L,H))
        successes=0
        assert [len(ls),len(hs)]==factors[side]
        for h in hs:
            for l in ls:
                u=invert(h*L+l,1 if side==0 else 3,n)
                assert registers(u,n)[1 if side==0 else 3]==h*L+l
                reg=registers(u,n); rr=registers(rot(u,r,n),n)
                successes+=all(rot(x,r,n)==y for x,y in zip(reg,rr))
    return *counts,*ranks,successes
def toggle(n,D):
    # Carry-in is common on every path that has preserved the requested XOR.
    count={0:1}
    for i in range(n-1):
        nxt=Counter(); g=G>>i&1
        for c,v in count.items():
            if D>>i&1 and c!=g: continue
            for x in (0,1): nxt[(x+g+c)>>1]+=v
        count=nxt
    return 2*sum(count.values())
def stride_trails(n):
    states={(0,0):1}
    for i in range(n-1):
        nxt=Counter();g=G>>i&1
        for (c,cost),v in states.items():
            if c==g: nxt[c,cost]+=v
            else:
                for d in (0,1): nxt[d,cost+1]+=v
        states=nxt
    costs=Counter()
    for (c,d),v in states.items():costs[d]+=v
    assert sum(v<<(n-d) for d,v in costs.items())==1<<n
    return sorted(costs.items())
def parity_floor(n):
    # Weighted moment of F's highest bit with the input linear form v_r.
    a,b=shifts(n); r=(n-1)%b; L=1<<(n-1)
    rows=[sum(1<<k for k in range(i,n,b)) & (L-1) for i in range(r+1)]
    assert rank(rows)<n-1
    return floor_sum(L,L,K2,0)&1
def one_round(n,k,alpha,beta):
    h=((k-1)&(1-k)).bit_length()-1
    upper=Fraction()
    for i in range(h+1,n):
        L=1<<(i-1)
        equals=strip(0,L,k,2*L,L)
        upper=max(upper,Fraction(max(equals,L-equals),L))
    witness=abs(Fraction(signed_carry(n,k,alpha,beta),1<<n))
    assert upper==witness
    return upper
def difference_patterns(n,D):
    states={(0,0,0):1}
    for i in range(n):
        nxt=Counter();g=G>>i&1;d=D>>i&1
        for (c,e,pattern),count in states.items():
            p=pattern|((c^e^d)<<i)
            for x in (0,1):nxt[(x+g+c)>>1,((x^d)+g+e)>>1,p]+=count
        states=nxt
    answer=Counter()
    for (_,_,p),c in states.items():answer[p]+=c
    assert sum(answer.values())==1<<n
    return answer
def bct1(n,k,j):
    # Orientation signs relative to input/output bit j.
    N=1<<n; step=1<<j; mod=1<<max(0,n-j-1)
    p=strip(0,step,k,2*step,step)
    equal=N*p//step
    return equal*(k%mod==1%mod)+(N-equal)*(k%mod==(-1)%mod)
def distinguishing_trials(correlation):
    p=(1+correlation)/2; a,D=p.numerator,p.denominator; b=D-a
    def cutoff(m):
        return ceil(-m*log(2*b/D)/log(a/b))
    def tail_le(m,k,theta):
        term=exp(lgamma(m+1)-lgamma(k+1)-lgamma(m-k+1)+k*log(theta)+(m-k)*log1p(-theta))
        total=term
        for j in range(k,0,-1):
            term*=j*(1-theta)/((m-j+1)*theta);total+=term
        return total
    def approximate(m):
        k=cutoff(m)
        return (tail_le(m,m-k,.5)+tail_le(m,k-1,float(p)))/2
    lo,hi=1,2
    while approximate(hi)>.05:hi*=2
    while hi-lo>1:
        m=(lo+hi)//2
        if approximate(m)>.05:lo=m
        else:hi=m
    def exact(m):
        k=cutoff(m); unit=(D//2)**m
        assert a**(k-1)*b**(m-k+1)<unit<=a**k*b**(m-k)
        term=b**m; miss=0; nC=1; false_pos=0
        for j in range(m+1):
            if j<k:
                miss+=term
                if j+1<k:term=term*(m-j)*a//((j+1)*b)
            else:false_pos+=nC
            if j<m:nC=nC*(m-j)//(j+1)
        error=Fraction(miss+false_pos*unit,2*D**m)
        return k,error
    oldk,old=exact(hi-1);k,new=exact(hi)
    assert old>Fraction(1,20)>=new
    return hi,k,float(old),float(new)
def selftest():
    for n in range(3,8):
        N=1<<n; mask=N-1
        for k in (K1,K2):
            for a in range(N):
                for b in range(N):
                    ref=sum((-1)**(((a&v)^(b&(k*v))).bit_count()&1) for v in range(N))
                    assert signed_carry(n,k,a,b)==ref
            for L in range(1,N+1):
                assert strip(0,L,k,N,L)==sum(k*x%N<L for x in range(L))
    for n in (8,10,12):
        N=1<<n;a,b=shifts(n);r=(n-1)%b
        regs=[registers(v,n) for v in range(N)]
        assert all(invert(reg[b],b,n)==u for u,reg in enumerate(regs) for b in range(5))
        assert parity_floor(n)==sum((y[1]>>r&1)*(y[-1]>>(n-1)) for y in regs)%2==1
        hist=Counter(u^((u+G)%N) for u in range(N))
        counts=Counter(hist.values())
        assert stride_trails(n)==sorted((n-(v.bit_length()-1),c) for v,c in counts.items())
        for D in range(N) if n==8 else [1<<j | 1<<(j-a) for j in range(a,min(n,2*a))]:
            assert toggle(n,D)==sum((((u^D)+G) & (N-1))==(((u+G)%N)^D) for u in range(N))
        for j in range(a,min(n,2*a)):
            D=(1<<j)|(1<<(j-a))
            ref=Counter(((u+G)%N)^(((u^D)+G)%N) for u in range(N))
            assert difference_patterns(n,D)==ref
        for k in (K1,K2):
            ik=pow(k,-1,N)
            for j in range(n):
                d=1<<j
                assert bct1(n,k,j)==sum((ik*((k*u)%N^d)%N)^(ik*((k*(u^d))%N^d)%N)==d for u in range(N))
        for rotbits in range(1,n):
            c1,c2,q1,q2,s=rotation(n,rotbits,N)
            assert [c1,c2]==[sum(k*rot(u,rotbits,n)%N==rot(k*u%N,rotbits,n) for u in range(N)) for k in (K1,K2)]
            assert [N>>q1,N>>q2]==[sum(ax(rot(u,rotbits,n),sh)==rot(ax(u,sh),rotbits,n) for u in range(N)) for sh in (a,b)]
            assert s==sum(all(rot(x,rotbits,n)==y for x,y in zip(regs[u],regs[rot(u,rotbits,n)])) for u in range(N))
    print('automata, floor sums, rotations, carry traces, parity certificate: exact exhaustive checks passed')
def main():
    selftest()
    print('iid_trials',*distinguishing_trials(Fraction(11441827,268435456)))
    for n in (12,16,20,24,32,64):
        a,b=shifts(n); N=1<<n
        print('nonperfect',n,one_round(n,K1,0x88,0x90),one_round(n,K2,0xf,0x8))
        print('bct1',n,[(j,bct1(n,K1,j),bct1(n,K2,j)) for j in range(n) if bct1(n,K1,j) or bct1(n,K2,j)])
        trail=stride_trails(n)
        print('stride',n,trail[0],sum(c for _,c in trail))
        print('toggles',n,[(j,str(Fraction(toggle(n,(1<<j)|(1<<(j-a))),N))) for j in range(a,min(2*a,n))])
        for j in range(a,min(n,2*a)):
            D=(1<<j)|(1<<(j-a));patterns=difference_patterns(n,D)
            assert patterns[D]==toggle(n,D)
            vals=Counter()
            for diff,count in patterns.items():
                v=ax(diff,a); vals[(v&-v).bit_length()-1]+=count
            print('toggleval',n,j,len(patterns),vals[j],sum(c for k,c in vals.items() if k<b))
        print('degree_moment',n,parity_floor(n))
        for r in range(1,n//2+1):
            print('rot',n,r,*rotation(n,r))
if __name__=='__main__':main()
