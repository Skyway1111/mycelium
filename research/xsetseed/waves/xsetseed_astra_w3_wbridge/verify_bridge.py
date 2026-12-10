from pathlib import Path
import random,subprocess,json
from language import G,K1
K2=0x94d049bb133111eb
def mixer(n,u):
    m=(1<<n)-1;a=(30*n+32)//64;b=(27*n+32)//64
    u&=m;y=(u^(u>>a))*K1&m
    return (y^(y>>b))*K2&m
def rows(n,kind,rng):
    m=(1<<n)-1
    if kind=='identity':return [(1<<i,1<<i) for i in range(n)]
    if kind=='oneside':return [(1<<i,0) for i in range(n)]
    if kind=='split':return [(1<<i,0) if i%2 else (0,1<<i) for i in range(n)]
    return [(1<<i,rng.getrandbits(n)) for i in range(n)]
def case(n,k,bits,kind,seed):
    rng=random.Random(seed);u=rng.getrandbits(n);l,h=mixer(n,u),mixer(n,u+G)
    eq=rows(n,kind,rng)
    # Random elementary row operations preserve the graph and make equations dense.
    for _ in range(7*n):
        i,j=rng.sample(range(n),2);eq[i]=(eq[i][0]^eq[j][0],eq[i][1]^eq[j][1])
    path=Path('cases')/f'{n}-{kind}-{seed}.txt'
    path.write_text(''.join(f'{a:x} {b:x} {((a&l)^(b&h)).bit_count()%2}\n' for a,b in eq))
    result=json.loads(subprocess.check_output(['./bridge',str(n),str(k),str(path),str(bits),'1',f'{u:x}']))
    assert f'{u:x}' in result['hits']
    return dict(**result,family=kind,seed=seed)
if __name__=='__main__':
    Path('cases').mkdir(exist_ok=True)
    with open('bridge_cases.jsonl','w',buffering=1) as out:
        for n in range(12,25):
            for t in ('dense','split') if n in (12,16,20,24) else ('dense',):
                print(json.dumps(case(n,1 if n<17 else 2,n,t,1347+n)),file=out)
        for t,k,seed in [('dense',k,231) for k in (1,3,4,5,6,7,8)]+[('dense',5,1221),('dense',5,913),('split',5,624),('identity',5,131),('oneside',5,228)]:
            print(json.dumps(case(64,k,23,t,seed)),file=out)
