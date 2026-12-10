from pathlib import Path
import json, subprocess
m=(1<<64)-1
k1=0xbf58476d1ce4e5b9;k2=0x94d049bb133111eb;g=0x9e3779b97f4a7c15
def f(x):
    x&=m;x=(x^(x>>30))*k1&m
    return (x^(x>>27))*k2&m
def undo(x):
    x=x*pow(k2,-1,m+1)&m;x^=x>>27;x^=x>>54
    x=x*pow(k1,-1,m+1)&m;x^=x>>30;x^=x>>60
    return x
for family in ('left','right','same'):
    word=0x8000000000000013
    u=(undo(word)-g)&m if family=='left' else undo(word)
    left=f(u);right=f(u+g)
    rows=[]
    for i in range(64):
        a=1<<i if family!='right' else 0
        b=1<<i if family!='left' else 0
        rhs=((left&a).bit_count()^(right&b).bit_count())&1 if family!='same' else 0
        rows.append(f'{a:016x} {b:016x} {rhs}')
    path=Path(f'input_{family}.txt');path.write_text('\n'.join(rows)+'\n')
    bits=30
    out=subprocess.check_output(['./stream_fast','--scan',str(path),'0',str(bits)],text=True,timeout=15)
    found=[int(v,16) for v in out.split()]
    assert found==([] if family=='same' else [u]),(family,found,hex(u))
    print(json.dumps(dict(family=family,bits=bits,found=found)))
