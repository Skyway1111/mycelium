"""Independent small-fiber interpolation, punctured designs, and transfer checks."""
import csv
import itertools
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from condition import data
from strip import digit_traces, description, mix


def rank(values):
    piv={}
    for z in values:
        while z:
            k=z.bit_length()-1
            if k not in piv:
                piv[k]=z
                break
            z^=piv[k]
    return len(piv)


def reference():
    src=list(csv.DictReader(open(Path(__file__).with_name('conditioned.csv'))))
    stats=Counter()
    fibers=points=0
    for n in range(12,25):
        for stride,p in itertools.product(('prod','alt'),(4,7)):
            d,ids,sy,tid=data(n,stride,p)
            groups={}
            for x,y,t in zip(ids,sy,tid):
                groups.setdefault(int(t),[]).append((int(x),int(y)))
            for points_in in groups.values():
                m=len(points_in)
                y=[sum(((v>>j)&1)<<i for i,(_,v) in enumerate(points_in)) for j in range(n)]
                design=[]
                for degree in range(d+1):
                    for subset in itertools.combinations(range(d),degree):
                        mask=sum(1<<j for j in subset)
                        design.append(sum((x&mask==mask)<<i for i,(x,_) in enumerate(points_in)))
                    if rank(design+y)==rank(design):
                        break
                def add(key,v):
                    stats[n,stride,p,key,v]+=1
                add('degree',degree)
                add('affine_span',rank([v^points_in[0][1] for _,v in points_in]))
                ls=[(1<<((j+1)*d//p))-(1<<(j*d//p)) for j in range(p)]
                for label,k in [('unary_defect',1),('pair_defect',2),('proper_defect',p-1)]:
                    cols=[]
                    for subset in itertools.combinations(ls,k):
                        mask=sum(subset)
                        features={}
                        for i,(x,_) in enumerate(points_in):
                            z=x&mask
                            features[z]=features.get(z,0)|(1<<i)
                        cols.extend(features.values())
                    add(label,rank(cols+y)-rank(cols))
                fibers+=1
                points+=m
    expected={(int(r['n']),r['stride'],int(r['lists']),r['metric'],int(r['value'])):int(r['fibers'])
              for r in src if r['n']!='64'}
    assert expected==stats
    return fibers,points


def transfer(blocks):
    mats=[]
    for digit in range(4):
        mat=[]
        for cin in (0,1):
            lengths=[4-digit-cin,digit+cin]
            mat.append(tuple(0 if k==0 else 1<<(k-1).bit_length() for k in lengths))
        mats.append(mat)
    maximum=0
    traces=0
    for setting in range(1<<(2*blocks)):
        x,y=1,0
        for j in range(blocks):
            (a,b),(c,d)=mats[(setting>>(2*j))&3]
            x,y=x*a+y*c,x*b+y*d
        if blocks<=4:
            total=sum(1<<free.bit_count() for _,_,_,free,_ in digit_traces(setting,2*blocks))
            assert total==x+y
            for raw in range(1<<(2*blocks)):
                true=0
                for carry,base,paired,free,shear in digit_traces(setting,2*blocks):
                    if raw&~free!=base:
                        continue
                    diff=raw^base
                    out=paired^diff^((diff&shear)<<1)
                    if out+(carry<<(2*blocks))==raw+setting: true+=1
                assert true==1
                traces+=1
        maximum=max(maximum,x+y)
    u,v=1,5
    for _ in range(blocks): u,v=v,4*v+4*u
    assert maximum==u
    return maximum,traces


def projection():
    # Exhaust every surjective r-row map on five bits and all targets.
    n=5
    block=(1,4,9,18,23)
    cases=0
    for r in (1,2,3):
        maps=second=0
        for rows in itertools.permutations(range(1,1<<n),r):
            if rank(rows)!=r: continue
            sizes=Counter(sum(((row&x).bit_count()%2)<<i for i,row in enumerate(rows)) for x in block)
            second+=sum(v*v for v in sizes.values()); maps+=1
        m=len(block)
        assert second*((1<<n)-1)==maps*m*((1<<n)-1+(m-1)*((1<<(n-r))-1))
        cases+=maps*(1<<r)
    return cases


def streams():
    n=12; N=1<<n
    script=str(Path(__file__).with_name('strip.py'))
    checked=emitted=0
    for form in ('saddle','wide','fixed','zero'):
        iscube=form in ('saddle','wide')
        start,_,c,U,g,_=description(n,form=='wide')
        k1=1+((1<<(n-1)) if c and form=='wide' else 0) if iscube else 371
        k2=1593
        if not iscube: g=0 if form=='zero' else 77
        seed=0 if iscube else 19
        delta=(mix(seed+g,n,k1,k2)-mix(seed,n,k1,k2))%N
        rows=[(1<<i,1<<(i if form=='zero' else n-1-i)) for i in range(n)]
        vals={}
        for u in range(N):
            x=mix(u,n,k1,k2);y=mix(u+g,n,k1,k2)
            if (u&~U if iscube else ((y-x)%N!=delta)): continue
            t=sum((((a&x).bit_count()^(b&y).bit_count())&1)<<i for i,(a,b) in enumerate(rows))
            vals.setdefault(t,[]).append(u)
        for target in (next(iter(vals)),1):
            args=[sys.executable,'-B',script,'solve',form if iscube else 'fixed',*map(str,(n,k1,k2,g,target))]
            if not iscube: args+=['--difference',str(delta)]
            result=subprocess.run(args,input=''.join(f'{a} {b}\n' for a,b in rows),text=True,capture_output=True,check=True)
            actual=sorted(map(int,result.stdout.split()))
            assert actual==vals.get(target,[])
            checked+=1; emitted+=len(actual)
    interior=str(Path(__file__).with_name('interior.py'))
    n=12; N=1<<n; k1,q,g=87,5,2241
    rows=''.join(f'{1<<i} {1<<i}\n' for i in range(n))
    for base,free in ((0,N-1),(5,0x3f0)):
        witness=base|(157&free)
        target=mix(witness,n,k1,q)^mix(witness+g,n,k1,q)
        args=[sys.executable,'-B',interior,'solve',*map(str,(n,k1,q,g,target,2,2)),'--base',str(base),'--free',str(free)]
        res=subprocess.run(args,input=rows,text=True,capture_output=True,check=True)
        hit=sorted(map(int,res.stdout.split()))
        assert hit==[u for u in range(N) if u&~free==base and mix(u,n,k1,q)^mix(u+g,n,k1,q)==target]
        checked+=1;emitted+=len(hit)
    return checked,emitted


if __name__=='__main__':
    print('check,parameter,measure,count',flush=True)
    fibers,points=reference()
    print('restricted_models,12-24,fibers',fibers,sep=',')
    print('restricted_models,12-24,vertices',points,sep=',')
    print('projection_moment,5,map_target_pairs',projection(),sep=',')
    lists,seeds=streams()
    print('stream,12,answer_lists',lists,sep=',')
    print('stream,12,seeds',seeds,sep=',')
    for k in (1,2,3,4,6,8):
        maximum,checks=transfer(k)
        print('two_bit_blocks',k,'maximum_padded_words',maximum,sep=',')
        print('two_bit_blocks',k,'exhaustive_raw_checks',checks,sep=',',flush=True)
