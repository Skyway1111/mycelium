"""Cross-check the public solver with the unmodified reference executable."""
from pathlib import Path
from tempfile import TemporaryDirectory
from subprocess import check_output, run
import os
import random

here = Path(__file__).resolve().parent
silver = 0x6a09e667f3bcc909
mask64 = (1<<64)-1
free = mask64 ^ (31|(63<<24)|(63<<54))


def tile(seed):
    word = (seed^silver)&free
    return sum(((word>>j)&1)<<i for i,j in enumerate(k for k in range(64) if free>>k&1))


with TemporaryDirectory(dir=here) as tmp:
    compiler_env = dict(os.environ, TMPDIR=tmp)
    ref = Path(tmp)/'reference'
    run(['c++','-O2','-fwrapv',here/'../../ref/worldtodecoration.cpp','-o',ref],check=True,env=compiler_env)
    rng = random.Random(98117)
    count = 0
    for seed in [0,mask64,1000,1<<63]+[rng.getrandbits(64) for _ in range(12)]:
        pair = [(1,0)] if count%2==0 else [(rng.randrange(-1048576,1048577),
                                              rng.randrange(-1048576,1048577)) for _ in range(2)]
        if len(pair)==2:
            (x,z),(y,w)=pair
            if (x|z)%2==0: x+=1
            if (x*w-z*y)%2==0:
                if x&1: w+=1
                else: y+=1
            pair=[(x,z),(y,w)]
        observations=[]
        for x,z in pair:
            lines=check_output([ref,str(seed),str(x),str(z)],text=True).splitlines()
            observations.append(int(lines[-1].split(' = ')[1]))
        args=[here/'axis','solve',str(observations[0]),str(tile(seed)),'1']
        if len(pair)==2: args.extend(map(str,(*pair[0],observations[1],*pair[1])))
        hits=list(map(int,check_output(args,text=True).splitlines()))
        assert seed in hits and len(set(hits))==len(hits)
        for s in hits:
            for loc,d in zip(pair,observations):
                line=check_output([ref,str(s),*map(str,loc)],text=True).splitlines()[-1]
                assert int(line.split(' = ')[1])==d
        count+=1
    print(f'{count} original CLI planted lists verified; every returned seed replayed')
