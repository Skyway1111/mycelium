import json,sys,subprocess
from collections import Counter
from common import instance
def levels(d,s,k,fix,carry):
    hist={1<<(2*carry):1};lv=[1]
    for i in range(k):
        nxt=Counter()
        for state,num in hist.items():
            to=[0]*4
            for c in range(4):
                if not state>>c&1:continue
                for a in range(2):
                    if i>=s and a!=(fix>>(i-s)&1):continue
                    for b in range(2):
                        if i<k-s and b!=(fix>>i&1):continue
                        l=a+(d>>i&1)+(c&1);h=b+(d>>(s+i)&1)+(c>>1)
                        if i==s-1 and l>>1!=carry:continue
                        to[(a^b)+2*((l^h)&1)]|=1<<((l>>1)+2*(h>>1))
            for k2 in to:
                if k2:nxt[k2]+=num
        hist=nxt;lv.append(sum(hist.values()))
    return lv
ref={(r['n'],r['trial']):r for r in map(json.loads,open('scan.jsonl'))}
for ns in sys.argv[1:]:
    n=int(ns);k=n//2
    for j in range(3):
        rows,d,t,seed,s=instance(n,j)
        L=[levels(d,s,k,f,c) for c in range(2) for f in range(1<<(k-s))]
        total=list(map(sum,zip(*L)))
        r=dict(n=n,trial=j,tree_levels=total,largest_slice=max(x[-1] for x in L))
        if n<=32:
            args=' '.join(map(str,[n,s,k,d,t,*rows]))
            a=json.loads(subprocess.check_output(['./lift','physical'],input=args,text=True))
            assert total==a['tree_levels'] and sorted(a['solutions'])==ref[n,j]['solutions']
            r.update(a)
        print(json.dumps(r),flush=True)

