"""Check and collect the exact wrapped-axis and stride target means at all nine native cuts."""
from fractions import Fraction as F
from pathlib import Path
import argparse,csv,json,os,subprocess
from structural import HERE

def generate():
    dest=HERE/'tmp'/'wrap-palette.txt';dest.parent.mkdir(exist_ok=True);dest.write_text(''.join('64 '+v for v in (HERE/'palette.txt').open()));return dest

def sample(exe,palette):
    for k,first,n in [(9,7000,30),(10,17400,100)]:
        args=[str(exe),str(k),str(palette),str(first),str(first+n)]
        a=list(map(int,subprocess.check_output(args,text=True).strip().split(',')))
        b=list(map(int,subprocess.check_output(args,text=True,env={**os.environ,'WRAP_LITERAL':'1'}).strip().split(',')))
        assert a[:9]==b[:9]
        print('direct axis integral',k,first,n,a[10],flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--cached',action='store_true');p.add_argument('--sample',action='store_true');o=p.parse_args()
    exe=HERE/'wrapped';palette=generate()
    if o.sample:sample(exe,palette);return
    old=json.loads((HERE.parent/'xsetseed_astra_w5_omegak'/'densities.jsonl').read_text().splitlines()[-1]);geo=json.loads((HERE/'geometry.json').read_text())['cuts']; data=[]
    for c in geo:
        k=c['k'];m=c['modulus'];out=HERE/'tmp'/f'wrapped-{k}.csv'
        if k<=10:
            if not o.cached:out.write_text(subprocess.check_output([str(exe),str(k),str(palette)],text=True))
            vals=list(map(int,out.read_text().strip().split(',')));cut,first,end,masks,total,p,ps,f,fs=vals[:9]
            assert (cut,first,end,masks)==(k,0,3**k,4**k) and 0<fs<=f<=p<=total and fs<=ps<=p
            if k==7:assert [total,p,f]==[old[s] for s in ('target_den','target_3','target_all')]
        else:
            assert c['always_saturated']==len(c['axis_palette']);total=p=ps=f=fs=1
        data.append((k,len(c['axis_palette']),c['always_saturated'],total,p,ps,f,fs,*[str(F(x*(1<<64),total)) for x in (p,f,fs)]))
    with (HERE/'wrapped.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow('k axes exhausted denominator coherent_num coherent_with_stride_num wrapped_num wrapped_with_stride_num mean_coherent mean_wrapped mean_wrapped_stride'.split());w.writerows(data)
if __name__=='__main__':main()
