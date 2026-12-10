import sys,subprocess,json
from common import instance
ours={(r['n'],r['trial']):r for r in map(json.loads,open('lift.jsonl'))}
for ns in sys.argv[1:]:
    n=int(ns)
    for trial in range(3):
        rows,d,t,seed,s=instance(n,trial)
        ans=json.loads(subprocess.check_output(['./scan'],input=' '.join(map(str,[n,s,d,t,*rows])),text=True))
        assert ans['solutions']==sorted(ours[n,trial]['solutions'])
        print(json.dumps(dict(n=n,trial=trial,**ans)),flush=True)

