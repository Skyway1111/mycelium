"""Check saved models independently of the bit-blasted circuits and compare exact truth sets."""
import csv,json,subprocess
from pathlib import Path
from experiment import ROOT,instance,pair,target_word
def audit():
    refs={(r['n'],r['trial']):r['solutions'] for r in map(json.loads,(ROOT/'reference.jsonl').open()) if r['free'] is None}
    checked=0;complete=0;model_count=0;oracle_count=0;wide=set()
    with (ROOT/'measurements.csv').open() as f:
        for row in csv.DictReader(f):
            n,t=int(row['n']),int(row['trial'])
            matrix,_=instance(n,t);target=target_word(n,t,row['target'] or 'planted')
            fixed,val=int(row['fixed']),int(row['values'])
            models=json.loads(row['solutions']);assert len(models)==len(set(models))
            for u in models:
                out=pair(u,n)
                assert u&fixed==val and all(((out^target)&r).bit_count()%2==0 for r in matrix)
            is_complete=row['complete']=='True';checked+=1;model_count+=len(models);complete+=is_complete
            if not is_complete:continue
            saved=json.loads(row['oracle']) if row['oracle'] else None
            if saved is not None:assert saved==sorted(models)
            ref=None
            if fixed==0 and row['target']=='planted' and (n,t) in refs:ref=refs[n,t]
            elif n-fixed.bit_count()<=16:
                # Use the Python integer implementation for an independent exhaustive check.
                fm=((1<<n)-1)^fixed;z=0;ref=[]
                while True:
                    u=val|z;y=pair(u,n)^target
                    if all((r&y).bit_count()%2==0 for r in matrix):ref.append(u)
                    z=(z-fm)&fm
                    if not z:break
                ref.sort()
            elif saved is not None:ref=saved
            if ref is not None:assert ref==sorted(models);oracle_count+=1
            if n==64:wide.add(row['backend'])
    auto=json.loads(subprocess.check_output([ROOT/'check_automaton'],text=True))
    linear=json.loads(subprocess.check_output([ROOT/'check_gauss'],text=True))
    return dict(trials=checked,complete=complete,verified_full_truth_sets=oracle_count,individual_models=model_count,word64_complete_backends=sorted(wide),automaton=auto,gauss=linear)
if __name__=='__main__':(ROOT/'audit.json').write_text(json.dumps(audit(),indent=2)+'\n')
