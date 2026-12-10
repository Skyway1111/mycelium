"""State-seam Cartesian sumsets, exact three-run compatibility and small-instance audits."""
from collections import defaultdict
from itertools import product
from random import Random
from language import (START,FINAL,advance,alternating,columns,direct,full_trans,shifts,support,minimal_widths)


def reverse(states,table):
    prev=0
    for d,mask in table:
        prev |= mask & (states>>d if d>=0 else states<<-d)
    return prev


def subwords(n,g,h,r,split):
    a,_=shifts(n)
    digits=list(columns(n,g,h,r))
    def words(seq,source,backward):
        entries=[(0,source)]
        for i in seq:
            tr=full_trans(*digits[i])
            obs=digits[i][-1]
            labels=[s for s in range(4) if s&~obs==0]
            new=[]
            for word,state in entries:
                for sym,step in zip(labels,tr):
                    dest=reverse(state,step) if backward else advance(state,step)
                    if dest:
                        new.append((word|((sym&1)<<i)|((sym>>1)<<(a+i)),dest))
            entries=new
        result=defaultdict(set)
        for word,state in entries:
            while state:
                bit=state&-state
                result[bit.bit_length()-1].add(word>>h)
                state-=bit
        return result
    lo=words(range(split),START,False)
    hi=words(range(a-1,split-1,-1),FINAL,True)
    return [(lo[q],hi[q]) for q in lo.keys()&hi.keys()]


def visible(n,p):
    _,b=shifts(n)
    bits=[]
    for i in range(n):
        if all(j<p for j in range(i,n,b)): bits.append(i)
    runs=[]
    for i in bits:
        if runs and runs[-1][1]==i: runs[-1]=(runs[-1][0],i+1)
        else:runs.append((i,i+1))
    return runs


def pack(x,runs):
    out=off=0
    for s,e in runs:
        out |= ((x>>s)&((1<<(e-s))-1))<<off
        off+=e-s
    return out


def exact_right(left,delta,runs):
    pos=off=0
    states={(0,0)}
    for start,end in runs:
        width=end-start
        if pos<start:
            size=1<<(start-pos);d=(delta>>pos)&(size-1)
            states={(tag,k) for tag,c in states for k in ((d+c)//size,(size-1+d+c)//size)}
        mask=(1<<width)-1
        base=((left>>off)&mask)+((delta>>start)&mask)
        states={(tag|(((base+c)&mask)<<off),(base+c)>>width) for tag,c in states}
        pos=end;off+=width
    return {i for i,c in states}


def lifts(n,g,S):
    a,_=shifts(n);m=1<<(n-a)
    W=2*(m-1)
    return sorted({d for s in S for j in range((g-W-s)//m,(g+W-s)//m+1)
                   if g-W<=(d:=s+j*m)<=g+W})


def exact_join(n,p,g,k,labels,subsets):
    """Two unary posting streams per checkpoint, with three-run floor errors."""
    runs=visible(n,p)
    widths=[e-s for s,e in runs]
    def add(x,y):
        base=out=0
        for w in widths:
            m=(1<<w)-1
            out|=(((x>>base)+(y>>base))&m)<<base;base+=w
        return out
    def neg(x):
        out=base=0
        for w in widths:
            out|=((-int(x>>base))&((1<<w)-1))<<base;base+=w
        return out
    out=set();proposals=0
    # delta = lo+hi+j*2^m. Enumerate O(1) global lift indices.
    a,_=shifts(n);m=1<<(n-a);W=2*(m-1)
    js=range((g-W)//m-1,(g+W)//m+1)
    errs=[]
    for ds in product(*(range(3) if s else (0,) for s,e in runs)):
        off=z=0
        for x,w in zip(ds,widths): z|=(x% (1<<w))<<off;off+=w
        errs.append(z)
    for lo,hi in subsets:
        posts=defaultdict(list)
        for i,(color,x) in enumerate(labels[0]):
            for u in lo:posts[color,add(x,pack(k*u,runs))].append((i,u))
        for j in js:
            for b,(color,y) in enumerate(labels[1]):
                for v in hi:
                    center=add(y,neg(pack(k*(v+j*m),runs)))
                    for err in set(errs):
                        for i,u in posts.get((color,add(center,neg(err))),()):
                            d=u+v+j*m
                            proposals+=1
                            if abs(d-g)<=W and y in exact_right(labels[0][i][1],k*d,runs):
                                out.add((i,b))
    return out,proposals


def cyclic_sum_size(S,width):
    q=1<<width
    if 2*len(S)>q:return q
    # Integer square in a carry-free radix, followed by cyclic coefficient folding.
    step=width+1;m=(1<<step)-1
    bits=sum(1<<(step*s) for s in S)
    coeff=bits*bits
    return sum(bool((coeff>>(step*i))&m or (coeff>>(step*(i+q)))&m) for i in range(q))


def main():
    rng=Random(180531)
    count=0
    for n in range(8,17):
        a,_=shifts(n);m=n-a
        for g in [alternating(n),rng.randrange(1<<n),0,((1<<a)-1)<<a]:
            S=direct(n,g)
            for h,r in [(0,m),(1,m-1),(a-1,m)]:
                subsets=subwords(n,g,h,r,a//2)
                combined={u+v for lo,hi in subsets for u in lo for v in hi}
                ref={(s>>h)&((1<<(r-h))-1) for s in S}
                assert combined==ref and len(ref)==support(n,g,h,r)
                count+=1
            assert cyclic_sum_size(S,m)==len({(u+v)% (1<<m) for u in S for v in S})
    print('full/projection/checkpoint checks',count)
    for n in (10,12,14):
        a,b=shifts(n);g=alternating(n);S=direct(n,g);ds=lifts(n,g,S)
        p=n-1;k=2*rng.randrange(1<<(n-1))+1;runs=visible(n,p)
        K=sum(e-s for s,e in runs)
        size=1<<K
        actual=0
        detailed=None
        for x in range(size):
            rights=set().union(*(exact_right(x,k*d,runs) for d in ds))
            actual+=len(rights)
            if x==0:detailed=rights
        all_tags=[pack(v,runs) for v in range(1<<n)]
        direct_rows=[0]*size
        increments=[k*d% (1<<n) for d in ds]
        bits=[1<<t for t in all_tags]
        for v,left_tag in enumerate(all_tags):
            unions=direct_rows[left_tag]
            for increment in increments:unions|=bits[(v+increment)% (1<<n)]
            direct_rows[left_tag]=unions
        assert sum(row.bit_count() for row in direct_rows)==actual
        assert direct_rows[0]==sum(1<<t for t in detailed)
        choices=tuple([(rng.randrange(3),rng.randrange(size)) for _ in range(13)] for j in range(2))
        wanted={(i,j) for i,(a0,x) in enumerate(choices[0]) for j,(a1,y) in enumerate(choices[1])
                if a0==a1 and any(y in exact_right(x,k*d,runs) for d in ds)}
        got,rep=exact_join(n,p,g,k,choices,subwords(n,g,0,n-a,a//2))
        assert got==wanted
        print('tags n,p,K,K1,admitted,total; split proposals,joined',n,p,K,k,actual,size**2,rep,len(got))
    for n in [32,64,128,256]:
        a,_=shifts(n);m=n-a
        for name,g in [('alternating',alternating(n)),('001',sum(1<<i for i in range(0,n,3))),
                       ('iid',Random(727+n).randrange(1<<n)),('progression',((1<<a)-1)<<a)]:
            val,peak=support(n,g,details=True)
            if name=='progression': assert val==1<<(m-1);double=val
            else: assert val>1<<(m-1); double=1<<m
            print('support',n,name,hex(g),val,double,peak)
            if n==64:
                print('minimal widths (full, [3,21), [10,30))',name,
                      *(max(minimal_widths(n,g,h,r)) for h,r in [(0,m),(3,21),(10,30)]))


if __name__=='__main__':
    main()
