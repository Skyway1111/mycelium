import csv
import subprocess
from measure import launch
from verify import forward

x,z=1<<20,0
seen=set()
with open('logs/full-domain.csv','w') as out:
    w=csv.writer(out)
    w.writerow('dec x z checked_prefixes solver_ms hit_count all_world_seeds'.split())
    for dec in [forward(1000,x,z),0,1,2,3,4,5,6,7,8,9,10]:
        ms,hits=launch('auto',dec,x,z,0,1<<39,0)
        raw=subprocess.check_output(['build/audit',str(dec),str(x),str(z)],text=True)
        ref=sorted(int(row.split()[1]) for row in raw.splitlines())
        assert ref==hits and all(forward(s,x,z)==dec for s in hits)
        w.writerow([dec,x,z,1<<39,ms,len(hits),' '.join(map(str,hits))]); out.flush()
        seen.add(min(2,len(hits)))
        if seen=={0,1,2}:break
    assert seen=={0,1,2},seen
