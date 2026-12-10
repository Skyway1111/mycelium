from summarize import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(7,3.6),layout='constrained')
for e,label,c,m in [('cp-seed','CP-SAT · fixed seed order','#11685b','o'),('bitwuzla','Bitwuzla','#7145a3','s'),('z3','Z3','#ac532b','^')]:
    ds=[d for n in NS if (d:=get(e,n,2))['complete']]
    ax.plot([d['n'] for d in ds],[d['wall'] for d in ds],marker=m,color=c,label=label)
ax.set_yscale('log');ax.set_xticks(NS);ax.set_xlabel('Seed width (bits)');ax.set_ylabel('Complete enumeration (seconds)')
ax.set_title('Two-round solver time on matched planted instances',loc='left',weight='bold')
ax.spines[['right','top']].set_visible(False);ax.grid(axis='y',alpha=.24);ax.legend(frameon=False)
fig.savefig(R/'scaling.png',dpi=150)
