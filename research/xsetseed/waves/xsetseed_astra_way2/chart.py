"""Plot the full-width fixed-point fiber multiplicities."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
j=next(x for x in json.loads((root/'fibers.json').read_text()) if (x['n'],x['k'])==(64,10))
vals=[j['solutions'].get(str(i),0) for i in range(6)]
fig,ax=plt.subplots(figsize=(6.4,2.9))
ax.bar(range(6),vals,color=['#6f7690','#267466','#418a7e','#418a7e','#418a7e','#418a7e'],width=.72)
ax.set(ylim=(0,120),xlabel='Seeds satisfying the ten rows in one fiber',ylabel='Fibers (of 256)')
ax.set_xticks(range(6))
for i,v in enumerate(vals):ax.text(i,v+2,str(v),ha='center',fontsize=10)
ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15)
fig.tight_layout();fig.savefig(root/'fiber-multiplicity.png',dpi=160)
(root/'fiber-multiplicity.html').write_text('<!DOCTYPE html><meta name="viewport" content="width=device-width,initial-scale=1"><img style="width:100%;max-width:620px;height:auto;display:block" alt="Full-width fixed-point fibers with zero to five satisfying seeds, in 256 fibers" src="'+str(root/'fiber-multiplicity.png')+'">')
