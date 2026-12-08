"""Reprice the exact inherited catalogue and run outward-rounded renewal slabs."""
from contextlib import redirect_stdout
from fractions import Fraction as Q
import io,json,subprocess,sys
from structural import HERE
W22=HERE.parent/'xsetseed_astra_w22_periodic_scores'
sys.path.insert(0,str(W22))
from graph import orbit
def main():
    tmp=HERE/'tmp';tmp.mkdir(exist_ok=True)
    source=W22/'tmp'/'patterns.txt'
    if source.exists():words=source.read_text()
    else:
        from planner import write
        w=io.StringIO()
        with redirect_stdout(w):write()
        words=w.getvalue()
    score=json.loads((HERE/'score7.json').read_text());key=set(orbit(7,0,0));output=[];n=0
    for ln in words.splitlines():
        L,s,t,p,c=map(int,ln.split())
        if L==7 and (s,t) in key:
            assert p<=score['gain_microbits_floor'];p=score['gain_microbits_floor'];c=score['cut_microbits_ceil'];n+=1
        output.append(f'{L} {s} {t} {p} {c}\n')
    assert n==32
    exe=tmp/'renewal'
    subprocess.run(['g++','-O3','-std=c++20',str(W22/'renewal.cpp'),'-o',str(exe)],check=True)
    slab=1024
    v=subprocess.run([str(exe),str(slab),'150000','5'],input=''.join(output),text=True,capture_output=True,check=True).stdout
    (HERE/'renewal.csv').write_text(v)
    _,_,_,h,scale,value,_,_,cut=map(int,v.splitlines()[-1].split(','))
    p=Q(62*value,25*h*scale*10**6);c=Q(62*cut,25*h*scale*10**6)
    assert c<Q(1,50)
    print(json.dumps(dict(width=7,slab=h,physical_words=len(output),gain=str(p),charge=str(c),decimal=float(p))))
if __name__=='__main__':main()
