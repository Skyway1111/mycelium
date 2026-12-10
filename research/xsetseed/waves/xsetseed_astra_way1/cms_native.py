import subprocess,json,sys
from sat import Circuit
from common import instance
for ns in sys.argv[1:]:
    n=int(ns)
    for trial in range(3):
        rows,d,t,seed,s=instance(n,trial);c=Circuit();ys=c.build(rows,d,t,s)
        assert ys==list(range(2,n+2))
        data=[[n,c.n,len(c.clauses),len(c.parities)]]
        for cl in c.clauses:data.append([len(cl),*cl])
        for xs,val in c.parities:
            pos=set()
            for x in xs:
                val^=x<0
                pos.symmetric_difference_update([abs(x)])
            data.append([len(pos),int(val),*sorted(pos)])
        lines='\n'.join(' '.join(map(str,line)) for line in data)
        r=json.loads(subprocess.check_output(['./cms_runner'],input=lines,text=True))
        answers=sorted(v['solution'] for v in r['checks'] if v['status']=='sat')
        baseline=next(v for v in map(json.loads,open('lift.jsonl')) if v['n']==n and v['trial']==trial)
        assert answers==sorted(baseline['solutions'])
        print(json.dumps(dict(n=n,trial=trial,**r)),flush=True)

