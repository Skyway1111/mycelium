import csv
from collections import defaultdict
from fractions import Fraction
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

widths=[12,16,20,24,32,64]
low,rows={},{}
for line in open('results.txt'):
    p=line.split()
    if not p:continue
    if p[0]=='lowwalsh':
        n=int(p[1]);low[n]=max(low.get(n,0),Fraction(int(p[4]),int(p[3])))
    if p[0] in ('rowwalsh','row32'):
        n=int(p[1]);rows[n]=int(p[2])/(1<<n)
cases=defaultdict(list)
for r in csv.DictReader(open('hybrid.csv')):
    cases[int(r['n']),int(r['d'])].append(r['status']=='exact')
fig,(a,b)=plt.subplots(1,2,figsize=(9,3.35),layout='constrained')
a.plot(widths,[float(low[n]) for n in widths],'o-',label='Mixer output masks 1–15',color='#166c78')
a.plot(sorted(rows),[rows[n] for n in sorted(rows)],'s-',label='All observed row masks',color='#ab4c25')
a.set_yscale('log');a.set_ylabel('Maximum absolute correlation')
b.set_ylabel('Cases completed within conflict budget');b.yaxis.set_major_formatter(PercentFormatter(1))
for d,marker,color in [(4,'o','#166c78'),(8,'s','#ab4c25'),(12,'^','#6a58a5')]:
    b.plot(widths,[sum(cases[n,d])/len(cases[n,d]) for n in widths],marker+'-',label=f'{d} free bits',color=color)
for ax in (a,b):
    ax.set_xlabel('Word width (bits)');ax.set_xticks(widths);ax.grid(axis='y',alpha=.23)
    ax.spines[['right','top']].set_visible(False);ax.legend(frameon=False,fontsize=8)
fig.savefig('measurements.png',dpi=165)
