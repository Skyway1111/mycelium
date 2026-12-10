"""Exercise the repriced physical reporter using a local copy of the integer score."""
from pathlib import Path
from random import Random
import importlib.util,json,subprocess,sys
from structural import HERE
W22=HERE.parent/'xsetseed_astra_w22_periodic_scores';sys.path.insert(0,str(W22))
import reporting,planner
spec=importlib.util.spec_from_file_location('wave22_verify',W22/'verify.py')
verify=importlib.util.module_from_spec(spec);spec.loader.exec_module(verify)

def main():
    local=HERE/'tmp'/'reporter';(local/'scores').mkdir(parents=True,exist_ok=True);(local/'tmp').mkdir(exist_ok=True)
    link=local/'scores'/'score-7-0-0.npz'
    if not link.exists():link.symlink_to(HERE/'score7.npz')
    binary=local/'tmp'/'native'
    if not binary.exists():
        if (W22/'tmp'/'native').exists():binary.symlink_to(W22/'tmp'/'native')
        else:
            # Build in this directory while retaining the original source tree.
            sys.path.insert(0,str(W22.parent/'xsetseed_astra_w21_highruns'))
            from build_native import source
            code=source();old='(ix.seen&mask(h+c))!=mask(h+c)';assert code.count(old)==1
            src=local/'tmp'/'report.cpp';src.write_text(code.replace(old,'((ix.seen>>h)&mask(c))!=mask(c)'))
            subprocess.run(['g++','-O3','-std=c++20',str(src),'-o',str(binary)],check=True)
    reporting.HERE=local
    price=json.loads((HERE/'score7.json').read_text());E=planner.offers().copy();E[7,0,0]=(price['gain_microbits_floor'],price['cut_microbits_ceil'],'score');reporting.offers=lambda:E
    with (HERE/'score-cases.csv').open('w') as f:
        print('mode,requested_width,requested_bits,seed,n,cut,oracle_bits,chart,passes,postings,probes,lifts,solutions',file=f)
        for n,bits in ((15,15),(18,18),(20,20),(64,15)):
            for i in range(4):
                seed=233600+i;g=1 if n==64 else 0
                for formal in (False,True):
                    res=verify.run(n,7,0,0,'score',bits,seed,0,g,formal)
                    print('formal' if formal else 'finite',n,bits,seed,res,sep=',',file=f)
                    f.flush()
    # The file entry point, with a completely forward integer seed scan.
    for n in (15,17):
        rng=Random(233230+n);mask=(1<<n)-1;a,_=planner.shifts(n)
        G=verify.instance(n,7,0,0,0,n);p=rng.randrange(mask)|1;q=rng.randrange(mask)|1
        def mix(u):
            u&=mask;y=((u^(u>>a))*p)&mask;b=planner.shifts(n)[1];return ((y^(y>>b))*q)&mask
        z=rng.randrange(mask);x=mix(z);y=mix(z+G);rows=[]
        for i in range(n):
            l=1<<i;r=rng.randrange(1<<n);rows.append((l,r,((l&x).bit_count()^(r&y).bit_count())&1))
        target=[]
        for u in range(1<<n):
            l,h=mix(u),mix(u+G)
            if all((((l&j).bit_count()^(h&k).bit_count())&1)==t for j,k,t in rows):target.append(u)
        for formal in (True,False):
            case=dict(n=n,K1=p,K2=q,G=G,rows=rows,cut=0,blocks=[(0,7,'score')],formal=formal)
            assert reporting.solve(case)==target and z in target
        print('file',n,target)
if __name__=='__main__':main()
