"""Way 1's known-offset problem, matched to the two-round matrix, target and plant."""
import json,subprocess,sys,time
from concurrent.futures import ThreadPoolExecutor,as_completed
from experiment import Circuit,ROOT,const,instance,pair,K1,K2,G,reduce_rows
def solve(n,t,cap):
    m=(1<<n)-1;a,b=(30*n+32)//64,(27*n+32)//64
    rows,seed=instance(n,t);z=pair(seed,n)
    def first(x):return ((x^(x>>a))*K1)&m
    y0=first(seed);offset=(first((seed+G)&m)-y0)&m
    c=Circuit();y=c.word(n);yh,_=c.add(y,const(offset,n))
    x=c.mul(c.shift(y,b),K2);xh=c.mul(c.shift(yh,b),K2)
    for r in reduce_rows(rows,range(2*n)):
        c.parity([v for j,v in enumerate(x+xh) if r>>j&1],(r&z).bit_count()&1)
    lines=[f'{n} {c.count} {len(c.cnf)} {len(c.xors)} 0',*[' '.join(map(str,[len(cl),*cl])) for cl in c.cnf],
           *[' '.join(map(str,[len(v),bit,*v])) for v,bit in c.xors],' '.join(map(str,y))]
    result=json.loads(subprocess.check_output([ROOT/'cms','default',str(cap)],input='\n'.join(lines)+'\n',text=True))
    def second(x):return (x^(x>>b))*K2&m
    for ans in result['solutions']:
        actual=second(ans)|(second((ans+offset)&m)<<n)
        assert all(((actual^z)&r).bit_count()%2==0 for r in rows)
    oracle=None
    if result['complete']:
        inp='\n'.join([f'{n} 0 0 0',*(f'{r&m} {r>>n} {(r&z).bit_count()&1}' for r in rows)])
        oracle=sorted(map(int,subprocess.check_output([ROOT/'oracle',str(offset)],input=inp,text=True).split()))
        assert sorted(result['solutions'])==oracle and y0 in oracle
    return dict(n=n,trial=t,cap=cap,offset=offset,planted_y=y0,oracle=oracle,**result)
if __name__=='__main__':
    if len(sys.argv)>1:print(json.dumps(solve(*map(int,sys.argv[1:]))))
    else:
        jobs=[(n,t,cap) for n,cap in [(12,5),(14,8),(16,15),(18,25),(20,45),(22,80),(24,160),(26,150),(28,200)] for t in (1,2)]
        with ThreadPoolExecutor(2) as p, (ROOT/'matched_one.jsonl').open('a',buffering=1) as f:
            for task in as_completed([p.submit(solve,*j) for j in jobs]):print(json.dumps(task.result()),file=f)
