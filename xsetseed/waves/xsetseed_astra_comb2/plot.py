"""Plot paired baseline trials with a common cohort at every displayed width."""
import json
from pathlib import Path
import statistics as st
import os,sys
ROOT=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.plotcache'))
try:
    import matplotlib
except ModuleNotFoundError:
    tag=f'cp{sys.version_info.major}{sys.version_info.minor}'
    for folder in (Path.home()/'.cache/uv/archive-v0').glob('*'):
        if not any((folder/x).exists() for x in ('matplotlib','numpy','PIL','contourpy','cycler','dateutil','kiwisolver','pyparsing','fontTools','packaging','six.py')):continue
        if any(any(tag in l or 'py3-none' in l or 'py2-none' in l for l in p.read_text().splitlines() if l.startswith('Tag:')) for p in folder.glob('*.dist-info/WHEEL')):sys.path.append(str(folder))
    import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter
def read(p):
    return [json.loads(l) for l in p.open()] if p.exists() else []
rr=read(ROOT/'baseline.jsonl')+read(ROOT/'extended.jsonl')
ok={(r['n'],r['trial']):r for r in rr if r['complete']}
matched={(r['n'],r['trial']):r for r in read(ROOT/'matched_one.jsonl') if r['complete']}
fig,axs=plt.subplots(1,2,figsize=(10.0,4.35),layout='constrained')
for ax,key,old,ylabel in zip(axs,['conflicts','seconds'],['conflicts','seconds'],['Cumulative conflicts','Wall time (seconds)']):
    ns=sorted(n for (n,t) in ok if t==1 and (n,2) in ok)
    for t in (1,2):
        ax.plot(ns,[ok[n,t][key] for n in ns],color='#348477',alpha=.27,lw=1)
    ax.plot(ns,[st.median(ok[n,t][key] for t in (1,2)) for n in ns],'-o',color='#14786a',lw=2.4,ms=5,label='Two rounds · trials 1–2')
    prev=sorted(n for n,t in matched if t==1 and n<=24 and (n,2) in matched)
    ax.plot(prev,[st.median(matched[n,t][key] for t in (1,2)) for n in prev],'--s',color='#576a98',ms=4,lw=1.65,label='One round · known difference')
    for n in (22,24):
        if n in ns:continue
        rs=[]
        for t in (1,2):
            candidates=[r for r in rr if r['n']==n and r['trial']==t]
            if candidates:rs.append(max(candidates,key=lambda r:(r['complete'],r['cpu'])))
        if rs:ax.scatter([n],[st.median(r[key] for r in rs)],marker='^',color='#a75032',s=38,label='Censored lower bound' if n==22 or 22 in ns else None)
    ax.set_yscale('log',base=2);ax.grid(axis='y',alpha=.2)
    ax.set_xticks(range(12,25,2));ax.set_xlabel('Word width (bits)');ax.set_ylabel(ylabel)
    ax.set_axisbelow(True);ax.spines[['top','right']].set_visible(False)
    ax.legend(fontsize=8,loc='upper left',frameon=False)
fig.suptitle('Complete seed enumeration with CryptoMiniSat',fontweight='bold',fontsize=14)
fig.savefig(ROOT/'scaling.png',dpi=175)
