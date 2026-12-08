from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
from experiment import ROOT,parser
import json

suite=sys.argv[1]
def task(n,t,*options):
    return [str(n),str(t),*map(str,options)]
if suite=='baseline':
    jobs=[task(n,t,'--cap',cap) for n,cap in [(12,4),(14,8),(16,30),(18,90),(20,260),(22,130),(24,130)] for t in range(3)]
elif suite=='compare':
    jobs=[task(n,t,'--basis',basis,'--extra',ext,'--backend',solver,'--cap',cap) for n,cap in [(12,5),(14,12),(16,32),(18,65)] for t in range(2) for basis,ext,solver in [('rref','base','cadical'),('light','base','gauss'),('hybrid','base','gauss'),('rref','carry','gauss'),('rref','inverse','gauss'),('rref','base','gauss')]]
elif suite=='orientation':
    jobs=[task(n,t,'--backend','gauss','--extra',ext,'--cap',cap) for n,cap in [(12,5),(14,10),(16,25),(18,75),(20,120)] for t in range(2) for ext in ('backward','center','meet')]
elif suite=='ablate':
    jobs=[task(n,t,'--basis',basis,'--backend',engine,'--cap',cap) for n,cap in [(12,5),(14,10),(16,25),(18,70),(20,150)] for t in range(2) for basis,engine in [('rref','nogauss'),('raw','gauss')]]
elif suite=='observed':
    jobs=[task(n,t,'--backend','up-observed','--extra','carry','--cap',cap) for n,cap in [(12,6),(14,18),(16,50),(18,115),(20,180)] for t in range(2)]
elif suite=='up_long':
    jobs=[task(20,t,'--backend',engine,'--extra','carry','--cap',cap) for engine,cap in [('up-incremental',540),('up-linear',420)] for t in (0,1)]
elif suite=='checked64':
    jobs=[task(64,t,'--free',free,'--slice',geometry,'--sample',sample,'--backend',engine,'--extra',extra,'--depth',depth,'--cap',18) for t in (0,2) for free,geometry in ((4,'high'),(6,'mixed')) for sample in (-1,4) for engine,extra,depth in [('native','carry',2),('up-incremental','carry',0),('gauss','inverse',0),('gauss','carryinterval',0)]]
elif suite=='interval':
    jobs=[task(n,t,'--backend','gauss','--extra','carryinterval','--cap',cap) for n,cap in [(12,5),(14,15),(16,35),(18,80),(20,150),(22,30),(24,20)] for t in range(2)]
elif suite=='deep64':
    jobs=[task(64,t,'--backend','gauss','--basis','rref','--cap',40) for t in range(2)]
elif suite=='root28':
    jobs=[task(n,t,'--backend',backend,'--cap',16) for n in (26,28) for t in range(2) for backend in ('gauss','cadical')]
elif suite=='reasons':
    jobs=[task(n,t,'--backend','up-reasons','--extra','carry','--cap',cap) for n,cap in [(12,8),(14,20),(16,60),(18,100)] for t in range(2)]
elif suite=='incremental':
    jobs=[task(n,t,'--backend','up-incremental','--extra','carry','--cap',cap) for n,cap in [(12,6),(14,20),(16,60),(18,130),(20,90),(22,20),(24,20),(64,6)] for t in range(2)]
elif suite=='ipasir':
    jobs=[task(n,t,'--backend',engine,'--extra','carry','--cap',cap) for n,cap in [(12,5),(14,18),(16,50),(18,110),(20,80),(64,4)] for t in range(2) for engine in ('up-linear','up-full','up-sparse')]
elif suite=='stern':
    jobs=[task(64,1,'--backend','gauss','--basis',basis,'--cap',6,*slice_args) for basis in ('stern','sternhybrid') for slice_args in ([],['--free','8','--sample','0','--slice','high'],['--free','8','--sample','-1','--slice','high'])]
elif suite=='guided':
    jobs=[task(n,t,'--backend','native','--extra','carry','--branch',branch,'--depth',8,'--cap',cap) for n,cap in [(12,6),(14,20),(16,45),(18,110),(20,170)] for t in range(2) for branch in ('delta','carry')]
elif suite=='focus':
    jobs=[task(n,t,'--backend',engine,'--extra',extra,'--depth',depth,'--cap',cap) for n,t,engine,extra,depth,cap in [
        (18,0,'native','carry',6,300),(18,0,'lookahead','carry',6,300),
        (20,0,'gauss','carry',0,360),(20,0,'gauss','base',0,250),(20,1,'gauss','base',0,180),
        (20,0,'gauss','inverse',0,260),(20,1,'gauss','inverse',0,180),
        (22,2,'native','carry',6,650),(22,1,'native','carry',6,700),
        (22,2,'gauss','carry',0,750),(22,1,'gauss','carry',0,850)]]
elif suite=='uniform':
    jobs=[task(n,t,'--backend','gauss','--target','uniform','--cap',cap) for n,cap in [(12,5),(14,10),(16,20),(18,60),(20,130)] for t in range(2)]
elif suite=='cover':
    jobs=[task(n,t,'--backend',backend,'--extra','cover','--cap',90) for n in (12,14,16,18,20,22,24,26,28) for t in range(2) for backend in ('gauss','cadical')]
elif suite=='wordcut':
    jobs=[task(n,t,'--backend',backend,'--extra','wordcut','--cap',180) for n in (12,14,16,18,20,22,24,26,28) for t in range(2) for backend in ('gauss','cadical')]
elif suite=='cadical_long':
    jobs=[task(n,t,'--backend','cadical','--cap',cap) for n,cap in [(22,1100),(24,2200)] for t in (1,2)]
elif suite=='cadical20':
    jobs=[task(20,0,'--backend','cadical','--cap',340),task(20,2,'--backend','cadical','--cap',340)]
elif suite=='fullwidth':
    jobs=[task(64,t,'--backend',engine,'--extra',ext,'--basis',basis,'--depth',depth,'--cap',5) for t in range(2) for engine,ext,basis,depth in [('gauss','base','rref',0),('gauss','base','light',0),('gauss','base','hybrid',0),('gauss','inverse','rref',0),('widegauss','carry','rref',0),('native','carry','rref',6),('cadical','base','rref',0)]]
elif suite=='wide':
    jobs=[task(n,t,'--backend','gauss','--cap',15,'--free',free,'--slice',geometry,'--sample',sample) for n in (26,28,64) for t in (0,1) for geometry in ('high','mixed') for free in (12,16) for sample in (3,)]
elif suite=='dynamic':
    jobs=[task(n,t,'--backend',backend,'--extra','carry','--depth',6,'--cap',cap) for n,cap in [(12,5),(14,12),(16,32),(18,70),(20,160)] for t in range(2) for backend in ('lookahead','native')]
elif suite=='scaling':
    jobs=[task(n,t,'--cap',cap,'--extra',extra,'--backend',backend,'--basis',basis) for n,cap in [(20,150),(22,45),(24,45)] for t in range(2) for extra,backend,basis in [('base','cadical','rref'),('carry','gauss','rref'),('base','gauss','light'),('base','gauss','hybrid')]]
elif suite=='branch':
    jobs=[task(n,t,'--branch',branch,'--depth',min(8,n-8),'--cap',80) for n in (12,14,16,18,20) for t in range(2) for branch in ('low','high','ymid','carry','xh')]
elif suite=='slices':
    jobs=[task(n,t,'--free',free,'--slice',pattern,'--sample',s,'--cap',12,'--backend','gauss','--basis',basis) for n in (22,24,26,28,64) for t in range(2) for pattern in ('high','mixed') for s in (-1,0) for free in (8,) for basis in (['rref','light','hybrid'] if (n,t,pattern)==(64,0,'high') else ['rref'])]
else:raise ValueError(suite)
# A completed or explicitly censored record satisfies its exact job specification.
keys=('n','trial','basis','extra','backend','branch','depth','cap','free','slice','sample','target')
dst=ROOT/(suite+'.jsonl')
saved=[json.loads(l) for l in dst.open()] if dst.exists() else []
def key(info):
    return tuple(info.get(k,'planted' if k=='target' else None) for k in keys)
done={key(row) for row in saved if 'error' not in row}
jobs=[job for job in jobs if key(vars(parser().parse_args(job))) not in done]
def work(job):
    py=Path.home()/'.local/share/uv/python/cpython-3.12-linux-x86_64-gnu/bin/python'
    dep=ROOT.parent/'xsetseed_astra_way1'/'satdeps'
    p=subprocess.run([py,ROOT/'experiment.py',*job],env={**os.environ,'PYTHONPATH':str(dep),'PYTHONDONTWRITEBYTECODE':'1'},capture_output=True,text=True)
    if p.returncode: return dict(error=p.stderr[-1600:],job=job)
    return json.loads(p.stdout)
with ThreadPoolExecutor(int(sys.argv[2])) as pool:
    from concurrent.futures import as_completed
    with open(ROOT/(suite+'.jsonl'),'a',buffering=1) as out:
        for f in as_completed([pool.submit(work,j) for j in jobs]):
            print(json.dumps(f.result()),file=out)
