import json,random,subprocess
from pathlib import Path
from verify_bridge import rows
def run(n,kind,seed,bits,small=False):
    rng=random.Random(seed);u=rng.getrandbits(n)
    path=Path('cases')/f'{n}-{kind}-{seed}.txt'
    if small:
        a=(30*n+32)//64;b=(27*n+32)//64
        def F(z):v=(z&((1<<n)-1));v^=v>>a;return v^(v>>b)
        eq=rows(n,kind,rng);l,h=F(u),F(u+1);path=Path('cases')/f'small-{n}-{kind}-{seed}.txt'
        path.write_text(''.join(f'{x:x} {y:x} {((l&x)^(h&y)).bit_count()%2}\n' for x,y in eq))
    args=['./runs',str(n),str(path),str(bits),'1',f'{u:x}']
    if small:args.append('small')
    z=json.loads(subprocess.check_output(args));assert f'{u:x}' in z['hits']
    return dict(**z,family=kind,seed=seed,small=small)
with open('runs_checks.jsonl','w',buffering=1) as out:
    for n in range(12,25):
        z=run(n,'dense',1347+n,n)
        assert sorted(z['hits'])==sorted(next(r['hits'] for r in map(json.loads,open('bridge_cases.jsonl')) if r['n']==n and r['family']=='dense'))
        print(json.dumps(z),file=out)
    for kind,seed in [('dense',231),('identity',131),('split',624)]:
        print(json.dumps(run(64,kind,seed,22)),file=out)
    print(json.dumps(run(64,'dense',231,22,True)),file=out)
