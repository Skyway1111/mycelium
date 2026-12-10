import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
root=Path(__file__).resolve().parent
data=json.loads((root/'spectra_64.json').read_text())[0]
fig,ax=plt.subplots(figsize=(7.0,3.2),layout='constrained')
for label,rec,color in [('Dense parity sign',data['sign'],'#273f8f'),('8-row indicator',data['indicators']['8'],'#077f76'),('64-row indicator',data['indicators']['64'],'#b05b30')]:
    v=np.square(np.array(rec['sv']));y=np.r_[0,np.cumsum(v)/v.sum()]
    ax.plot(np.arange(y.size),y,label=label,color=color,lw=2.1)
ax.axhline(.99,color='#555555',lw=.7,linestyle='--')
ax.set(xlim=(0,256),ylim=(0,1.04),xlabel='Retained singular components',ylabel='Squared singular-value mass')
ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.spines[['top','right']].set_visible(False);ax.legend(loc='lower right',frameon=False)
ax.grid(axis='y',alpha=.15)
fig.savefig(root/'spectrum.svg')
svg=(root/'spectrum.svg').read_text()
(root/'spectrum.html').write_text('<!doctype html><meta charset="utf-8"><style>figure{margin:0}svg{width:100%;height:300px}figcaption{color:var(--muted-foreground);font:14px var(--font-sans)}</style><figure>'+svg[svg.index('<svg'):]+
'<figcaption>Full-width mixer, 16 free input bits. Retaining 99% of the mass takes 197 components for the dense parity, 127 for eight rows and one for the planted full target.</figcaption></figure>')

