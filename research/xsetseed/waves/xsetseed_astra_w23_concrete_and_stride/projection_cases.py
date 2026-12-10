"""Complete native targets with an independently constructed, enumerable projected graph."""
import argparse
import csv
from random import Random
import subprocess
from public_cases import HERE, G, M, SILVER, mix, inv, masks, signed


def main(smoke=False):
    rng=Random(236410)
    results=[]
    mat=HERE/'tmp'/'rank.matrix'
    for rank in ((0,4) if smoke else (0,1,4,8,12,16)):
        for side in (0,1):
            basis=masks(rng)[:rank]
            functionals=masks(rng)[:rank]
            change=masks(rng)
            def transform(x):
                z=0
                for b,m in zip(basis,functionals):
                    if (x&m).bit_count()&1:z^=b
                return z
            other_rows=[]
            for row in change:
                z=0
                for b,m in zip(basis,functionals):
                    if (row&b).bit_count()&1:z^=m
                other_rows.append(z)
            plant=rng.getrandbits(64)
            chosen,opposite=mix(plant),mix(plant+G)
            if side:chosen,opposite=opposite,chosen
            offset=chosen^transform(opposite)
            direct=[0]
            for v in basis:direct.extend([x^v for x in direct])
            assert len(set(direct))==1<<rank
            for planted in (True,False):
                target=offset if planted else rng.getrandbits(64)
                want=[]
                for delta in direct:
                    x=target^delta
                    u=(inv(x)-G)&M if side else inv(x)
                    other=mix(u) if side else mix(u+G)
                    if x^transform(other)==target:want.append(u)
                assert not planted or plant in want
                for mode in ('solve','minecraft'):
                    mask=lambda x:(x^(x<<31)^(x<<62))&M if mode=='minecraft' else x
                    rows=[]
                    for x,y in zip(change,other_rows):
                        l,h=(y,x) if side else (x,y)
                        rows.append(f'{mask(l):016x} {mask(h):016x} {(x&target).bit_count()&1}')
                    mat.write_text('\n'.join(rows)+'\n')
                    lines=subprocess.check_output([HERE/'word','rank-'+mode,mat],text=True).splitlines()
                    if mode=='minecraft':
                        got=sorted(map(int,lines));expected=sorted(signed(u^SILVER) for u in want)
                    else:
                        got=sorted(int(s,16) for s in lines);expected=sorted(want)
                    assert got==expected
                    results.append((rank,'right' if side else 'left',mode,int(planted),len(direct),len(got)))
    if smoke:
        print(len(results),'small whole-target projections passed')
        return
    with (HERE/'projection-cases.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['smaller_rank','enumerated_shore','mode','planted','projection_points','solutions'])
        w.writerows(results)
    print(len(results),'complete targets matched')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true')
    main(p.parse_args().smoke)
