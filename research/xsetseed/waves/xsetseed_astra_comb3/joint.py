"""Exact shared-seed straight-line transfer with delayed XOR shifts."""
from contractions import *

def go(n,free):
    B=inputs(n)[0]
    A=independent(random.Random(21491+n),n,n)
    whole=free==n
    base=0 if whole else (0x3a948f45d81caa31 % (1<<n))&~((1<<free)-1)
    results=[]
    for r in [4,8,12,16]:
        if r>n:continue
        entries=[n,free,base,r,*(x for q in zip(A[:r],B[:r]) for x in q)]
        out=child('joint',entries)
        control=child('seed',entries)
        assert out['hits']==control['hits']
        out.update(r=r,direct_seconds=control['emit_seconds'])
        results.append(out)
    return dict(n=n,free=free,base=hex(base),trials=results)

if __name__=='__main__':
    for val in sys.argv[1:]:
        n,free=map(int,val.split('/'))
        v=go(n,free)
        Path(f'joint{n}_{free}.json').write_text(json.dumps(v,indent=1)+'\n')
        print(n,free,v['trials'][-1]['hits'],flush=True)
