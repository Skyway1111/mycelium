import json,subprocess,sys
from collections import Counter
from common import instance

def counts(n,d,s,k):
    level={5:1};counts=[1]
    for i in range(k):
        nxt=Counter()
        for state,num in level.items():
            masks=[0]*4
            for c in range(4):
                if not state>>c&1:continue
                for a in range(2):
                    for b in range(2):
                        l=a+(d>>i&1)+(c&1);h=b+(d>>(s+i)&1)+(c>>1)
                        masks[(a^b)+2*((l^h)&1)]|=1<<((l>>1)+2*(h>>1))
            for m in masks:
                if m:nxt[m]+=num
        level=nxt;counts.append(sum(level.values()))
    return counts
if __name__=='__main__':
    for ns in sys.argv[1:]:
        n=int(ns)
        for trial in range(3):
            rows,d,t,seed,s=instance(n,trial)
            cut=n//2
            levels=counts(n,d,s,cut)
            r=dict(n=n,trial=trial,cut=cut,delta=hex(d),tree_levels=levels)
            if n<=32:
                args=' '.join(map(str,[n,s,cut,d,t,*rows]))
                a=json.loads(subprocess.check_output(['./lift'],input=args,text=True))
                assert a['tree_levels']==levels and seed in a['solutions'] and len(set(a['solutions']))==len(a['solutions'])
                r.update(a)
                if n<=24:
                    from structure import Model,np,U
                    model=Model(n,trial)
                    got=np.flatnonzero(model.syndrome(np.arange(1<<n,dtype=U))==U(t))
                    assert sorted(map(int,got))==sorted(a['solutions'])
                    r['brute_verified']=True
            print(json.dumps(r),flush=True)

