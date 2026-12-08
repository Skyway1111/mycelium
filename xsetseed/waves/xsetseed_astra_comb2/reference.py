from experiment import ROOT,instance,pair,independent
import json,time,subprocess
def measure(n,trial,free=None):
    rows,plant=instance(n,trial);m=(1<<n)-1;z=pair(plant,n)
    fixed=0 if free is None else m^((1<<free)-1);val=plant&fixed
    inputs='\n'.join([f'{n} 0 {fixed} {val}',*(f'{r&m} {r>>n} {(r&z).bit_count()&1}' for r in rows)])
    start=time.perf_counter()
    ans=sorted(map(int,subprocess.check_output([ROOT/'oracle'],input=inputs,text=True).split()))
    seconds=time.perf_counter()-start
    assert plant in ans
    return dict(n=n,trial=trial,free=free,planted=plant,rankL=len(list(independent(r&m for r in rows))),rankH=len(list(independent(r>>n for r in rows))),
                target=sum(((r&z).bit_count()&1)<<i for i,r in enumerate(rows)),solutions=ans,seconds=seconds)
if __name__=='__main__':
 for n in (12,14,16,18,20,22,24,26,28,64):
    for t in (0,1,2):
        print(json.dumps(measure(n,t,24 if n==64 else None)),flush=True)
