"""Certified finite lattice minima and matched odd-word controls, with fixed seeds."""
import argparse
import csv
import io
import itertools
import random
import statistics
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
K1, K2, G = 0xbf58476d1ce4e5b9, 0x94d049bb133111eb, 0x9e3779b97f4a7c15
N = 1 << 64
NAMES = ('K1', 'K2', 'I', 'J', 'G')

def cases(p, triple, focused=False):
    k, l, g = triple
    i,j = pow(k,-1,N), pow(l,-1,N)
    words = k,l,i,j,g
    def make(name, shifts, word, inf):
        return name, shifts, [(word << s) % (1 << p) for s in shifts], inf
    if focused:
        for t in ((0,), (0,27), (0,14,27), (0,18,36), (0,27,30), (0,13,27,40)):
            for name,word in zip(NAMES,words):
                yield make(name+'-focus',t,word,True)
        return
    for m in range(1,9):
        even = tuple(t*p//m for t in range(m))
        aligned = [0] + [s for s in (27,30) if 0<s<p]
        aligned = aligned[:m]
        while len(aligned)<m:
            s=max((s for s in range(p) if s not in aligned),
                  key=lambda s:(min([abs(s-t) for t in aligned]+[p-s]),-s))
            aligned.append(s)
        for name,word in zip(NAMES,words):
            yield make(name+'-even',even,word,m<=2)
            aligned_tuple=tuple(sorted(aligned))
            if aligned_tuple!=even:
                yield make(name+'-aligned',aligned_tuple,word,m<=2)
        terms=[k,l,k*l,g,k<<30,l<<27,i,j][:m]
        yield 'joint',(),[t%(1<<p) for t in terms],m<=2

def suite(controls, quick):
    random_source=random.Random(1837041)
    triples=[(K1,K2,G)] + [tuple(random_source.getrandbits(64)|1 for _ in range(3)) for _ in range(controls)]
    jobs=[]; data=[]
    for idx,triple in enumerate(triples):
        for focused,precisions in [(False, [16,27,54,64] if quick else range(16,65)),(True,[54])]:
            for p in precisions:
                for name,shifts,terms,inf in cases(p,triple,focused):
                    jobs.append((idx,p,name,shifts,terms,inf))
                    data.append(f'{p} {len(terms)} {int(inf)} '+ ' '.join(map(str,terms)))
    proc=subprocess.run([HERE/'.lattice'], input='\n'.join(data)+'\n',text=True,capture_output=True,check=True)
    return jobs,proc.stdout.splitlines()

def small_check():
    cases=[]; ref=[]
    for p in range(2,6):
        for a in range(1,1<<p,2):
            for terms in ([a],[a,2*a],[a,(3*a+2)%(1<<p)]):
                m=len(terms); h=1<<p
                vectors=[]
                for xs in itertools.product(range(-h//2,h//2+1),repeat=m):
                    r=(sum(u*v for u,v in zip(xs,terms))+h//2)%h-h//2
                    if any(xs) or r: vectors.append(xs+(r,))
                for flag,pool in ((1,vectors),(2,[v for v in vectors if v[0]&1])):
                    e=min(sum(x*x for x in v) for v in pool); s=min(max(map(abs,v)) for v in pool)
                    cases.append(f'{p} {m} {flag} '+' '.join(map(str,terms))); ref.append((e,s))
    lines=subprocess.check_output([HERE/'.lattice'],input='\n'.join(cases),text=True).splitlines()
    assert len(ref)==len(lines)
    for line,rs,case in zip(lines,ref,cases):
        e,*allv=map(int,line.split()); v=allv[:1+int(case.split()[1])]; assert (e,max(map(abs,v)))==rs
    print('exhaustive Euclidean and maximum-coordinate minima, ordinary and odd-pivot:',len(lines))

def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('--quick', action='store_true')
    arg.add_argument('--controls',type=int,default=12)
    arg.add_argument('--test',action='store_true')
    args=arg.parse_args()
    if args.test: small_check(); return
    jobs,lines=suite(args.controls,args.quick)
    assert len(jobs)==len(lines)
    results={}; trivial=0
    for (idx,p,name,shifts,terms,inf),line in zip(jobs,lines):
        length,*allv=map(int,line.split()); mod=1<<p
        v,eu=allv[:len(terms)+1],allv[len(terms)+1:]
        assert (sum(a*b for a,b in zip(eu,terms))-eu[-1])%mod==0 and sum(x*x for x in eu)==length
        assert (sum(a*b for a,b in zip(v,terms))-v[-1])%mod==0 and any(v)
        q=sum(a<<s for a,s in zip(v,shifts))%mod if shifts else None
        vacuous=int(q==0 and v[-1]==0) if shifts else int(not any(terms[t]*v[t] for t in range(len(terms))))
        height=max(map(abs,v))
        assert inf or sum(x*x for x in v)==length
        key=(p,name,len(terms),shifts)
        if idx==0:
            results[key]=(v,length,height,vacuous,inf,[],[],eu)
            trivial+=vacuous
        else:
            results[key][5].append(length);results[key][6].append(height)
    buf=io.StringIO(); w=csv.writer(buf,lineterminator='\n')
    w.writerow(('p','family','m','shifts','norm2_min','vector','height','height_certified','vacuous','controls_norm2_min','controls_norm2_median','controls_norm2_max','controls_height_median','controls_le_norm2','euclidean_vector'))
    for (p,name,m,shifts),(v,length,h,vac,inf,ls,hs,eu) in results.items():
        w.writerow((p,name,m,' '.join(map(str,shifts)),length,' '.join(map(str,v)),h,int(inf),vac,min(ls),statistics.median(ls),max(ls),statistics.median(hs),sum(x<=length for x in ls),' '.join(map(str,eu))))
    if not args.quick: (HERE/'lattice.csv').write_text(buf.getvalue())
    print('lattices',len(jobs),'production',len(results),'controls',args.controls,'zero-information production vectors',trivial)

if __name__=='__main__': main()
