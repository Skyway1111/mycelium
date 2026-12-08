"""Produce tables solely from incrementally written, reference-checked results."""
import json,math,statistics
from pathlib import Path
from common import DATA
R=DATA.parent; NS=list(range(10,21,2))
engines=['bitwuzla','z3','cp-word','cp-hybrid','cp-seed','highs']
def get(e,n,r):
    p=DATA/f'{e}_{n}_0_{r}.json';q=DATA/'extra'/p.name
    orig=json.loads(p.read_text()) if p.exists() and p.stat().st_size else {}
    extra=json.loads(q.read_text()) if q.exists() and q.stat().st_size else {}
    return orig if orig.get('complete') else (extra or orig)
def slope(x,y):
    mx=statistics.mean(x);my=statistics.mean(y)
    return sum((i-mx)*(j-my) for i,j in zip(x,y))/sum((i-mx)**2 for i in x)
def table(head,rows):
    return '\n'.join(['| '+' | '.join(map(str,head))+' |','|'+'|'.join(['---']*len(head))+'|',*['| '+' | '.join(map(str,row))+' |' for row in rows]])
def val(d,field):
    if not d:return 'pending'
    return (f"{d[field]:.3f}" if field=='wall' else f"{d[field]:,}")+('' if d['complete'] else '†')
def metrics():
    timing=table(['Bits']+engines,[[n,*[' / '.join(val(get(e,n,r),'wall') for r in [2,1]) for e in engines]] for n in NS])
    events=[]
    for e in ['cp-word','cp-hybrid','cp-seed','highs']:
        for r in [2,1]:
            rr=[get(e,n,r) for n in NS]
            events.append([e,r,*[(val(d,'branches')+((' / '+val(d,'conflicts')) if e!='highs' else '')) if d else 'pending' for d in rr]])
    ec=table(['Solver','Rounds',*NS],events)
    slopes=[];ss=[]
    for e in engines:
        for r in [2,1]:
            rr=[d for n in ([8]+NS if e=='highs' else NS) if (d:=get(e,n,r)).get('complete')]
            if len(rr)<2:continue
            def fit(field):
                vs=[d.get(field) for d in rr]
                if not all(vs):return '—'
                return round(slope([d['n'] for d in rr],[math.log2(v) for v in vs]),5)
            z=[e,r,','.join(str(d['n']) for d in rr),fit('wall'),fit('branches'),fit('conflicts')]
            slopes.append(z);ss.append(dict(zip(['solver','rounds','widths','wall','branches','conflicts'],z)))
    sl=table(['Solver','Rounds','Complete widths','Wall','Branches or nodes','Conflicts'],slopes)
    z=[]
    for r in (2,1):
        rr=[d for n in NS if (d:=get('z3',n,r)).get('complete')]
        ns=[d['n'] for d in rr];counts=[d['checks'][0] for d in rr]
        vs=lambda k:[d[k] for d in counts]
        z.append([r,','.join(map(str,ns)),','.join(map(str,vs('sat conflicts'))),','.join(map(str,vs('sat decisions'))),round(slope(ns,[math.log2(i) for i in vs('sat conflicts')]),5),round(slope(ns,[math.log2(i) for i in vs('sat decisions')]),5)])
    z3=table(['Rounds','Widths','First-check conflicts','First-check decisions','Conflict slope','Decision slope'],z)
    return timing,ec,sl,z3,ss
def alg():
    rr=[]
    for n in [*range(8,19),20]:
        d=json.loads((DATA/f'alg_{n}_{n}_0_whole_0.json').read_text());e=json.loads((DATA/f'alg_{n}_{n}_0_whole_1.json').read_text())
        row=lambda w:w['polar']['stages'][-1]['free_after_linear']
        rr.append([n,len(d['oracle']),d['gates'],row(d),e['gates'],row(e),next(i for i,k in enumerate(d['low_degree_dimensions']) if k),f"{d['poly_wall']:.3f}",f"{d['word_xors']:,}"])
    a=table(['Bits','Seeds','AND auxiliaries','Free MQ variables','With D auxiliaries','With D free','Lowest projected degree','ANF seconds','ANF word XORs'],rr)
    rows=[]
    for kind in ['high','low','random','carry-free','first-high','graph']:
        ds=[json.loads(p.read_text()) for p in sorted(DATA.glob(f'alg_64_12_*_{kind}_0.json'))]
        d=next(p for p in ds if p['trial']==0)
        rows.append([kind,len(ds),sum(x['xl']['refuted'] for x in ds),d['gates'],d['polar']['stages'][-1]['free_after_linear'],min(x['xl']['rows'] for x in ds),max(x['xl']['rows'] for x in ds),f"{d['xl']['row_xors']:,}",f"{d['xl']['row_xor_words']:,}"])
    return a,table(['12-free-bit family','Empty slices','Refuted','Auxiliaries (trial 0)','Free after XL2 (trial 0)','Min rows','Max rows','Row XORs (trial 0)','64-bit XOR words (trial 0)'],rows)
if __name__=='__main__':
    a,b,c,z,s=metrics();g,h=alg()
    (DATA/'tables.json').write_text(json.dumps(dict(time=a,event=b,slopes=c,z3=z,algebra=g,slices=h,fit=s),indent=2))
    print(a,c,g,h,sep='\n\n')
