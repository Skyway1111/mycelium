from pathlib import Path
from fractions import Fraction
import os
from summarize import rows,paired,median
HERE=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(HERE/'build/mpl'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
t=rows('best.csv');ks=[7,8,9,10]
fig,axes=plt.subplots(1,2,figsize=(9.0,3.25),gridspec_kw={'width_ratios':[1.15,1]})
palette=['#884c17','#3859a8','#087f71']
for (label,ok),col in zip([
    ('512 signed axes + stride',lambda r:r['filter'].startswith('wrapped')),
    ('512-bit dot',lambda r:r['filter']=='strict binary' and r['bits_or_variants']=='512'),
    ('3D table, 8 tags/anchor',lambda r:r['filter']=='3D torus' and r['parameter']=='lift 4')],palette):
    data=[next(r for r in t if int(r['k'])==k and ok(r)) for k in ks]
    v=[100*float(Fraction(int(r['numerator']),int(r['denominator']))) for r in data]
    axes[0].plot(ks,v,'o-',color=col,label=label,lw=2,ms=5)
axes[0].set(yscale='log',xticks=ks,xlabel='Cut k',ylabel='Affine pairs passing (%)')
axes[0].legend(frameon=False,fontsize=8,loc='upper left')
p=paired('gpu-paired40.csv')['S7mixsep'];rates=[median(p,0,'trillion_per_s'),median(p,1,'trillion_per_s')];ax=axes[1]
ax.barh([1,0],rates,color=['#657683','#087f71'],height=.43)
for i,r in enumerate(rates):ax.text(r+.15,1-i,f'{r:.2f}',va='center',fontsize=9)
threshold=2**64/(15*86400*1e12);ax.axvline(threshold,lw=1.5,color='#884c17',ls='--')
ax.text(threshold-.1,1.53,'15-day rate',ha='right',color='#884c17',fontsize=8)
ax.set(yticks=[1,0],yticklabels=['P6635','Cut 7'],ylim=(-.65,1.8),xlim=(0,15.7),xlabel='Trillion affine points / second')
axes[0].set_title('Uniform-target filtering',loc='left',fontsize=12)
ax.set_title('RTX 5080, paired $2^{40}$ sections',loc='left',fontsize=12)
for a in axes:
    a.spines[['top','right']].set_visible(False)
    a.grid(axis='y' if a is axes[0] else 'x',alpha=.17);a.set_axisbelow(True);a.tick_params(labelsize=8.5)
fig.tight_layout(w_pad=2);fig.savefig(HERE/'results.png',dpi=180,bbox_inches='tight',pad_inches=.12)
