import json,subprocess
from pathlib import Path
from lattice import signed
from language import Language
def lowcounts(k):
    n=64;p=11;mask=(1<<p)-1
    clear=mask&~(((1<<k)-1)<<max(10-k,0))
    lang=Language(64,11,11);pairs=list(lang.words());lang.clear()
    partial={(a&clear,b&clear) for a,b in pairs}
    return len(pairs),len(partial)<< (2*(11-clear.bit_count()))
rows=[]
for cfg in json.load(open('lattice.json')):
    n,k,m=cfg['n'],cfg['k'],cfg['m']
    if n!=64 or k not in (3,4,5,6,7,8):continue
    W=cfg['widths'][0];full,partial=lowcounts(k)
    for method,qs in [('old3',[15289,289426,12738]),('lattice',[abs(signed(q,m)) for q,_ in cfg['dual']])]:
        rs=[min(m//2,sum(abs(signed(q*p,m))*w for p,w in zip(cfg['p'],cfg['widths']))) for q in qs]
        line=' '.join(map(str,[k,*[x for pair in zip(qs,rs) for x in pair]]))
        _,count,mod,low,high,den=map(int,subprocess.check_output(['./density'],input=line+'\n',text=True).split())
        rows.append(dict(k=k,method=method,residues=count,modulus=mod,least=low,most=high,den=den,
                         partial=partial,full=full,out_of=4**11))
Path('density.json').write_text(json.dumps(rows,indent=1)+'\n')
for r in rows:
    if r['k']==5:print(r)
