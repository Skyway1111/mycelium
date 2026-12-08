import json
from pathlib import Path
from algebra import specimen
from mq import nonzero,total
from common import DATA

def verify(d):
    c,eq,oracle=specimen(d['n'],d['f'],d['trial'],d['kind'],d['extraD'])
    f=c.f;L=1<<f;allbits=(1<<L)-1
    w=[allbits]
    for j in range(f):
        block=1<<(1<<j)
        w.append((allbits//(block+1))*block)
    def read(v):return total(w[j] for j in nonzero(v))
    for a,b,_ in c.gates:w.append(read(a)&read(b))
    synd=[read(v) for v in eq];v=0
    for r,bits in d['xl']['proof']:
        x=synd[r]
        for b in bits:x&=w[1+b]
        v^=x
    assert v==allbits and not oracle
    return len(d['xl']['proof'])
if __name__=='__main__':
    checked={}
    for path in sorted(DATA.glob('alg_*.json')):
        d=json.loads(path.read_text())
        if d.get('xl',{}).get('proof'):checked[path.name]=verify(d)
    print(json.dumps(dict(count=len(checked),certificate_terms=checked)))
