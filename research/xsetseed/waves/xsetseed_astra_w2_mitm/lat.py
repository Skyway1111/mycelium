from spectra import *
import subprocess
for n in map(int,sys.argv[1:]):
    m=Model(n); words=syndrome(m,np.arange(1<<n,dtype=np.uint64),'y')
    f=ROOT/f'lat{n}.bin';words.astype('<u4').tofile(f)
    row=json.loads(subprocess.check_output([ROOT/'walsh',str(n),str(f)]));dump(f'lat{n}.jsonl',[row]);f.unlink()
    print(n,row['signed_sum'],row['seconds'],flush=True)
