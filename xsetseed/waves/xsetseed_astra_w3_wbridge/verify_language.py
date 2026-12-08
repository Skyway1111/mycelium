from bands import Bands
from language import Language
import subprocess,random,json,struct,sys
from pathlib import Path
def verify(n,l,r,free,base,generate=True):
    path=Path('oracle.tmp')
    seen=int(subprocess.check_output(['./oracle',str(n),str(l),str(r),f'{free:x}',f'{base:x}',str(path)]))
    a=Bands(n,l,r,((1<<n)-1)^free,base)
    assert a.count()==seen,(n,l,r,seen,a.count())
    if generate:
        if l+r<=32:
            buf=bytearray(path.stat().st_size)
            for x,y in a.words():
                t=x|(y<<l);buf[t>>3]|=1<<(t%8)
            assert buf==path.read_bytes()
        else:
            vals=sorted(x|(y<<l) for x,y in a.words())
            assert len(vals)==seen and b''.join(struct.pack('<Q',v) for v in vals)==path.read_bytes()
    path.unlink();a.clear()
    return dict(n=n,left=l,right=r,free=hex(free),base=hex(base),words=seen,set_compared=generate)
if __name__=='__main__':
    rows=json.load(open('prefix_all.json'));rng=random.Random(5541)
    with open('language_checks.jsonl','w',buffering=1) as f:
        for n in range(12,25):
            l=n//2;r=n-l
            for x,y in {(l,r),((n+3)//4,n-(n+3)//4)}:
                print(json.dumps(verify(n,x,y,(1<<n)-1,0)),file=f)
        for n in (12,16,20,24,28):
            for d in (0,1,2,4):
                r=min((v for v in rows if v['n']==n and v['d']==d),key=lambda v:v['words'])
                print(json.dumps(verify(n,r['left'],r['right'],(1<<n)-1,0,False)),file=f)
        for l in (18,32,46):
            for _ in range(2):
                free=sum(1<<i for i in rng.sample(range(64),18))
                print(json.dumps(verify(64,l,64-l,free,rng.getrandbits(64))),file=f)
