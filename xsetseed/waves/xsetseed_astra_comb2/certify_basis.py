from experiment import ROOT,instance,bases,independent
import json,subprocess,time
records=[]
for n in (12,14,16,18,20,22,24,26,28):
 for t in range(2):
    rows,_=instance(n,t);start=time.perf_counter()
    light=list(map(int,subprocess.check_output([ROOT/'light'],input=' '.join(map(str,[n,*rows])),text=True).split()))
    secs=time.perf_counter()-start
    rr,isd=bases(n,t)
    assert len(light)==n and len(list(independent(light+rr)))==n
    records.append(dict(n=n,trial=t,seconds=secs,exact_weights=sorted(w.bit_count() for w in light),isd_weights=sorted(w.bit_count() for w in isd),exact_rows=light))
    print(n,t,secs,flush=True)
(ROOT/'basis_certificate.json').write_text(json.dumps(records)+'\n')
