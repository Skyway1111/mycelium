"""Export the proved saddle-cube rates of equation (2)."""
from math import log2,sqrt
import os
from pathlib import Path
import tempfile

HERE=Path(__file__).resolve().parent
with tempfile.TemporaryDirectory(dir=HERE) as cache:
    os.environ['MPLCONFIGDIR']=cache
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    c=(32*(1-1/(2*2**(113/128)-1))-20)/2
    beta=log2(2+2*sqrt(2))/2-1
    h=np.linspace(0,64,641)
    w=np.minimum(57,20+c+h)
    rate=(c+np.maximum(0,w+w-(20+c)-64)/(3-2*beta))/(20+2*c)
    fig,ax=plt.subplots(figsize=(7.4,3.5),layout='constrained')
    ax.plot(h,rate,color='#1a6484',linewidth=2.6)
    ax.axhline(.555,linewidth=1,color='#555',linestyle='--')
    ax.text(2,.569,'Refined-cube threshold 0.555',color='#444',fontsize=9)
    ax.scatter([32],[np.interp(32,h,rate)],color='#1a6484',s=22)
    ax.annotate('Half word  0.3680',(32,np.interp(32,h,rate)),xytext=(12,.28),arrowprops={'arrowstyle':'-','color':'#888'},fontsize=9)
    ax.text(43,.49,'Unrestricted  0.5487',color='#1a6484',fontsize=9)
    ax.set(xlabel='Short-residue height h in units of n/64',ylabel='Time exponent in H for K₁ = 1',xlim=(0,64),ylim=(0,.635))
    ax.spines[['top','right']].set_visible(False)
    fig.savefig(HERE/'saddle.png',dpi=160)
