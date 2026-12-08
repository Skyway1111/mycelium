from experiment import *
def build(trial):
    rows,_=instance(64,trial)
    start=time.perf_counter();p=subprocess.run([ROOT/'stern','7000'],input='\n'.join(f'{r&((1<<64)-1)} {r>>64}' for r in rows),text=True,capture_output=True,check=True)
    z=[a|b<<64 for a,b in (map(int,l.split()) for l in p.stdout.splitlines())]
    assert len(z)==len(list(independent(z)))==64 and len(list(independent(z+rows)))==64
    return dict(trial=trial,words=z,weights=[w.bit_count() for w in z],seconds=time.perf_counter()-start)
(ROOT/'stern64.json').write_text(json.dumps([build(t) for t in (0,1)])+'\n')
