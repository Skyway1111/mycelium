"""Paired native section comparisons for finite lattice filters."""
import argparse
import functools
import itertools
import random
import subprocess
import numpy as np
from verify import PROD,HERE,band,close,mask,segments
N=1<<64;I=pow(PROD[0],-1,N);J=pow(PROD[1],-1,N);G=PROD[2];W=2*mask(34)
def matrix(x):
    x^=x>>17;x^=(x<<33)&mask(64);x^=x>>11;x^=(x<<19)&mask(64)
    return x
def forward(u):
    u%=N;y=PROD[0]*(u^(u>>30))%N
    return PROD[1]*(y^(y>>27))%N
def sample(seed,blocks,width):
    rng=random.Random(seed);left=[];right=[];planted=[]
    for _ in range(blocks):
        u=rng.getrandbits(64);a,b=forward(u),forward(u+G);t=matrix(a)^b
        basis=[]
        for pos in range(width):
            v=(1<<pos)|(rng.getrandbits(64-width)<<width)
            basis.append(v)
        points=[a]
        for v in basis:points.extend([x^v for x in points])
        planted.append(len(left));left.extend(points);right.extend(matrix(x)^t for x in points)
    return np.array(left,dtype=np.uint64),np.array(right,dtype=np.uint64),planted
@functools.cache
def grid(top,start,L):
    m=1<<(64-top);e=close(band(64-top,top)|band(start,L),27)&(m-1)
    rays=[(I<<s,(1<<w)-1) for s,w in segments(e)]
    q=' '.join(map(str,[64-top,len(rays),-1,W,*[r for _,r in rays],*[v%m for v,_ in rays]]))
    v=list(map(int,subprocess.check_output([HERE/'.lattice'],text=True,input=q+'\n').split()))
    return e,[(np.uint64(a),np.uint64(t)) for a,t in zip(v[::2],v[1::2]) if t<m//2]
def compare(case,data):
    p,den,r,top,ell,L=case
    assert (den*J-r)%(1<<p)==0
    s=64-top-p
    e,axes=grid(top,s,L);m=(1<<(64-top))-1
    def labels(x):
        base=x & np.uint64(mask(64)^(band(s,ell)|band(64-top,top)))
        w=(base[:,None]+(np.arange(1<<ell,dtype=np.uint64)<<np.uint64(s)))*np.uint64(J)
        y=(w^(w>>27)^(w>>54))&np.uint64(m^e)
        return np.sort(y*np.uint64(I)&np.uint64(m),axis=1)
    a,b,plants=data;l=labels(a);h=labels(b)
    posted=sum(v.shape[0]+np.count_nonzero(v[:,1:]!=v[:,:-1]) for v in (l,h))
    passed=np.zeros(len(a),dtype=bool)
    for j,k in itertools.product(range(l.shape[1]),range(h.shape[1])):
        diff=h[:,k]-np.uint64(G)-l[:,j];valid=np.ones(len(a),dtype=bool)
        for q,lim in axes:
            z=diff*q&np.uint64(m);valid&=np.minimum(z,-z&np.uint64(m))<=lim
        passed|=valid
    assert all(passed[i] for i in plants)
    return int(sum(passed)),int(posted),len(a)
def local():
    rng=random.Random(180720);controls=[rng.getrandbits(64)|1 for _ in range(96)]
    print('p,ell,L,den,r,production_mean,min_per_base,max_per_base,control_min_mean,control_median_mean,control_max_mean')
    for p,ell,L,d,r in [(6,3,3,1,3),(9,5,4,21,-1),(14,8,8,13,-25),(14,7,8,13,-25),(16,8,8,425,443),(27,7,8,1723,-9615)]:
        assert (d*J-r)%(1<<p)==0
        def distribution(j):
            u=np.arange(1<<ell,dtype=np.int64)
            a=((j&mask(p))*u)&mask(p)
            # Every within-block starting phase; the external high block just translates the labels.
            bins=((a[None,:]+np.arange(1<<L,dtype=np.int64)[:,None])&mask(p))>>L
            bins.sort(axis=1)
            return 1+(bins[:,1:]!=bins[:,:-1]).sum(axis=1)
        v=distribution(J);controls_mean=[distribution(j).mean() for j in controls]
        print(p,ell,L,d,r,float(v.mean()),int(v.min()),int(v.max()),
              min(controls_mean),np.median(controls_mean),max(controls_mean),sep=',')
def odd():
    print('shifts,shortest_odd_Euclidean_squared,shortest_odd_sup,shortest_odd_sup_vector,first_hole_bits,exit_states,distinct_after_next_digit')
    p=54
    for taps in [(0,), (0,27),(0,14,27),(0,18,36),(0,27,30),(0,13,27,40)]:
        args=' '.join(map(str,[p,len(taps),2,*[J*(1<<s)%(1<<p) for s in taps]]))
        length,*vec=map(int,subprocess.check_output([HERE/'.lattice'],input=args+'\n',text=True).split())
        h=vec[:len(taps)+1];r=h[-1];d=h[0]
        ell=min(6,taps[1] if len(taps)>1 else p//2)
        C=1<<ell;inv=pow(d,-1,C)
        cs={(r*x-d*((r*x*inv)%C))//C for x in range(C)}
        remain=(taps[1] if len(taps)>1 else p)-ell
        print(' '.join(map(str,taps)),length,max(map(abs,h)),' '.join(map(str,h)),ell,len(cs),len({x% (1<<remain) for x in cs}),sep=',')
def main():
    arg=argparse.ArgumentParser();arg.add_argument('mode',choices=('local','sections','odd'));args=arg.parse_args()
    if args.mode=='local':local();return
    if args.mode=='odd':odd();return
    cal=sample(180718,2,8);hold=sample(180719,8,11)
    certs=[(0,1,1),(6,1,3),(9,21,-1),(14,13,-25),(16,425,443),(27,1723,-9615)]
    print('selection,p,den,r,top,ell,L,raw_bits,cal_pass,hold_pass,hold_pairs,mean_unary_labels,normalized_unit_work')
    def score(c,data):
        hits,posts,count=compare(c,data)
        return (hits/count+posts/count/2**(c[3]+c[4]),hits/count,posts/count)
    for p,d,r in certs:
        options=[(p,d,r,8-e,e,L) for e in range(1,5) for L in range(min(p,12)+1)] if p else [(p,d,r,8,0,0)]
        cache={c:compare(c,cal) for c in options}
        for label,fit in [('fewest_hits',lambda c:cache[c][:2]),('unit_work',lambda c:(cache[c][0]+cache[c][1]/256,cache[c][1]))]:
            best=min(options,key=lambda c:(fit(c),c));passed,posts,count=compare(best,hold);k=best[3]+best[4]
            print(label,*best,k,cache[best][0],passed,count,f'{posts/(2*count):.5f}',f'{(passed+posts/2**k)/count:.8f}',sep=',')
    options=[(0,1,1,t,0,0) for t in range(3,11)]
    best=min(options,key=lambda c:score(c,cal));passed,posts,count=compare(best,hold)
    print('top_cut_unit_work',*best,best[3],compare(best,cal)[0],passed,count,f'{posts/(2*count):.5f}',f'{score(best,hold)[0]:.8f}',sep=',')
if __name__=='__main__':main()
