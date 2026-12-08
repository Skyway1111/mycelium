"""Build deterministic projection covers and run complete-seed / affine-section comparisons."""
import argparse
import itertools
import subprocess
import sys
import tempfile
from pathlib import Path
from random import Random
from language import shifts, alternating

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'xsetseed_astra_w3_lll'))
from lattice import lll,det


def cover(runs,s):
    if not runs:
        return [0]
    pairs=[list(itertools.combinations(range(h,h+length),2)) for h,length in runs]
    sizes=[s]*len(runs) if isinstance(s,int) else s
    if len(sizes)!=len(runs):raise ValueError('one selector size per block required')
    choices=[list(itertools.combinations(range(h,h+length),k)) for (h,length),k in zip(runs,sizes)]
    def masks(options):
        for groups in itertools.product(*options):
            yield sum(1<<i for group in groups for i in group)
    forbidden=list(masks(pairs))
    universe=(1<<len(forbidden))-1
    covering={}
    for sel in masks(choices):
        if len(forbidden)>8:
            # Bytes are accumulated little-endian, without repeated bignum copying.
            bits=bytearray((len(forbidden)+7)//8)
            for i,w in enumerate(forbidden):
                if not (sel&w): bits[i//8] |= 1<<(i%8)
            members=int.from_bytes(bits,'little')
        else:
            members=sum(1<<i for i,w in enumerate(forbidden) if not (sel&w))
        covering[sel]=members
    chosen=[]
    while universe:
        best=max(covering,key=lambda k:(covering[k]&universe).bit_count())
        members=covering.pop(best)
        assert members&universe
        universe &= ~members
        chosen.append(best)
    assert all(any(not (sel&w) for sel in chosen) for w in forbidden)
    return chosen


def grid(n,cut,k1):
    a,b=shifts(n)
    p=n-cut
    mod=1<<p
    visible=mod-1
    coefficients=[]
    weights=[2*((1<<(n-a))-1)]
    for delta in range(b,n,b):
        lo,hi=max(0,p-delta),n-delta
        if lo>=hi: continue
        visible &= ~(((1<<(hi-lo))-1)<<lo)
        coefficients.append((pow(k1,-1,mod)<<lo)%mod)
        weights.append((1<<(hi-lo))-1)
    rows=[[1,*coefficients]]
    rows+= [[0,*[int(i==j)*mod for j in range(len(coefficients))]]
            for i in range(len(coefficients))]
    reduced=lll([[x*w for x,w in zip(row,weights)] for row in rows])
    rows=[[x//w for x,w in zip(row,weights)] for row in reduced]
    assert abs(det(rows))==mod**len(coefficients)
    axes=[]
    for row in rows:
        assert all((row[0]*c-x)%mod==0 for c,x in zip(coefficients,row[1:]))
        radius=min(mod//2,sum(abs(x)*w for x,w in zip(row,weights)))
        axes.append((abs(row[0])%mod,(radius-1).bit_length()))
    return visible,axes


def case(n,cut,bits,seed,family,runs,s,mode='ordinary',product_geometry=False):
    a,_=shifts(n)
    rng=Random(seed)
    k1,k2=[rng.getrandbits(n)|1 for _ in range(2)]
    if mode=='native':
        k1,k2=0xbf58476d1ce4e5b9,0x94d049bb133111eb
    stride=rng.getrandbits(n)
    if mode=='alternating': stride=alternating(n)
    if family=='empty': stride=0
    for start,length in runs:
        for lane in [0,a]:
            mask=((1<<length)-1)<<(lane+start)
            if rng.randrange(2) and family!='empty': stride |=mask
            else: stride &=~mask
    selectors=cover(runs,s)
    visible,axes=grid(n,cut,k1)
    items=[n,cut,bits,seed,family,stride,k1,k2,visible,len(runs)]
    items.extend(x for run in runs for x in run)
    items.extend([len(selectors),*selectors,len(axes)])
    items.extend(x for axis in axes for x in axis)
    items.append(int(product_geometry))
    with tempfile.NamedTemporaryFile(dir=HERE,mode='w',suffix='.case') as f:
        f.write(' '.join(map(str,items))); f.flush()
        result=subprocess.run([str(HERE/'reporter'),f.name],check=True,text=True,capture_output=True)
    return result.stdout.strip()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--product',action='store_true')
    args=ap.parse_args()
    if args.product:
        print('n,missing,bits,family,blocks,selectors,probes,lifts,repeat_hits,solutions',flush=True)
        for n in ([12,20] if args.smoke else range(12,25)):
            a,b=shifts(n)
            g=max(1,(n-19+2)//3)
            ell=n-g-2*b
            blocks=[(0,ell)] if ell>=3 else []
            print(case(n,g,n,3600+n,'regular' if n%2 else 'singular',blocks,1,
                       product_geometry=True),flush=True)
        if not args.smoke:
            print(case(64,0,20,360064,'singular',[(0,13),(13,13)],1,product_geometry=True),flush=True)
        return
    print('n,missing,bits,family,blocks,selectors,probes,lifts,repeat_hits,solutions',flush=True)
    for n in ([12,20] if args.smoke else range(12,25)):
        a,b=shifts(n)
        runs=[(0,3),(3,3)] if n%2==0 else [(0,a)]
        print(case(n,0,n,1800+n,'regular' if n%2 else 'singular',runs,1),flush=True)
        cut=1 if n>=18 else 2
        ell=n-cut-2*b
        prefix=[(0,ell)] if ell>=3 else []
        print(case(n,cut,n,2400+n,'overlap' if n%3==0 else 'regular',prefix,1),flush=True)
    if args.smoke: return
    for n,cut,bits,fam,runs,s,mode in [
            (64,4,20,'regular',[(0,3),(3,3)],1,'native'),
            (64,2,20,'singular',[(0,8)],3,'ordinary'),
            (64,0,19,'regular',[(0,13),(13,13)],1,'ordinary'),
            (64,6,20,'overlap',[],0,'alternating'),
            (14,0,14,'empty',[(0,6)],2,'ordinary')]:
        print(case(n,cut,bits,180064+cut,fam,runs,s,mode),flush=True)


if __name__=='__main__':
    main()
