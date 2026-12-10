"""Exact stable-bit energy certificate, slope counts, and dimension examples."""
from fractions import Fraction
from math import log2
from random import Random
import json
import sys
from pathlib import Path
from verify import w13, symmetric_matrix


def walsh(a):
    a=list(a)
    h=1
    while h<len(a):
        for i in range(0,len(a),2*h):
            for j in range(i,i+h):
                a[j],a[j+h]=a[j]+a[j+h],a[j]-a[j+h]
        h*=2
    return a


def energy(length):
    m=1<<length
    stable=[(9*x-1)//(m//2)==(9*x+9)//(m//2) for x in range(m)]
    digit=[((9*x-1)//(m//2))&1 for x in range(m)]
    A=walsh(stable); B=walsh((1-2*g)*s for g,s in zip(digit,stable))
    dif=sum(a**4-b**4 for a,b in zip(A,B))
    assert dif%(2*m)==0
    count=dif//(2*m)
    if length==6:
        direct=sum(1 for x in range(m) for y in range(m) for z in range(m)
                   if stable[x] and stable[y] and stable[z] and stable[x^y^z]
                   and digit[x]^digit[y]^digit[z]^digit[x^y^z])
        assert count==direct==18432
    return count


def phase(x,n):
    b=(27*n+32)//64; mod=(1<<n)-1
    raw=3*x&mod
    y=raw
    for j in range(b,n,b): y^=raw>>j
    return 3*y&mod


def check_words():
    rng=Random(1414114); checked=0
    for n in [*range(12,25),64,128,192,320]:
        a,b=(30*n+32)//64,(27*n+32)//64; r=a//4
        for t in range(min(1<<r,2048)):
            x=t<<(n-r)
            assert phase(x,n)>>(n-r)==9*t% (1<<r)
            checked+=1
        for _ in range(400):
            x=rng.getrandbits(n)
            j=rng.randint(n-b+2,n-1)
            raw=3*x% (1<<n)
            y=raw
            for q in range(b,n,b): y^=raw>>q
            incoming=(9*(x% (1<<j))+3*(y-raw))//(1<<j)
            assert -1<=incoming<=9
            assert phase(x,n)>>j==(9*(x>>j)+incoming)% (1<<(n-j))
            checked+=1
    return checked


def top_flat():
    n=64; r=7; m=1<<r
    f=[phase(x<<(n-r),n)>>(n-r) for x in range(m)]
    direct=sum(f[x]^f[y]^f[z]==f[x^y^z] for x in range(m) for y in range(m) for z in range(m))
    transform=sum(t**4 for c in range(m) for t in walsh([1-2*((v&c).bit_count()%2) for v in f]))
    assert transform==direct*m*m
    return dict(bits=r,good=direct,triples=m**3,energy=str(Fraction(direct,m**3)))


def ranks():
    rows_out=[]
    for s in (1,2,4):
        n=64*s
        for m in (0,2*s):
            rows=symmetric_matrix(n,6*s,m,Random(1514+n+m))
            # Both old invariants are monotone in the cuts.
            low=w13.rows_rank(n,rows,27*s,27*s)
            z=54*s-w13.high_rank(n,rows,27*s,27*s)
            assert (low,z)==(2*m,6*s)
            w=Fraction(30*s+z-m,4)
            rate=n-w-m
            assert rate==Fraction((110 if not m else 107)*s,2)
            rows_out.append(dict(n=n,singles=m,old_low_max=low,old_high_max=z,
                                 balanced_cut=str(w),log_time=str(rate)))
        n=64*s; rows=symmetric_matrix(n,0,2*s,Random(514+n),True)
        assert w13.rows_rank(n,rows,27*s,27*s)==54*s-w13.high_rank(n,rows,27*s,27*s)==0
        assert all(any(row>>i&1 for row in rows) for i in range(2*n))
        rows_out.append(dict(n=n,interior=2*s,old_low_max=0,old_high_max=0,
                             balanced_cut=str(7*s),log_time=str(55*s)))
    return rows_out


def figure():
    import matplotlib.pyplot as plt
    plt.rcParams.update({"svg.fonttype":"none","svg.hashsalt":"wave14a","font.size":10})
    fig,ax=plt.subplots(figsize=(7.0,3.85),layout="constrained")
    ax.axhline(12.5,color="#626871",ls=":",linewidth=1.4)
    ax.text(.2,12.59,"Universal tile budget",color="#505760",fontsize=9)
    # With m=2^(n-k), the limiting terms are N, the fine proposals, and the colored proposals.
    for bins,color,pattern in [(7.5,"#775399","-"),(9,"#247369","--"),(10,"#1a5688","-.")]:
        xs=[i/100 for i in range(801)]
        ys=[max(10,3+x,13-bins+x) for x in xs]
        ax.plot(xs,ys,pattern,color=color,linewidth=2.3,label=f"{bins:g} s cell bits")
    ax.set(xlim=(0,8),ylim=(9.78,13.75),xticks=range(9),yticks=[10,11,12,13],
           xlabel=r"First-inverse height  $\log_2 |c| \;/\;s$",
           ylabel=r"Tile exponent  $\log_2 T \;/\;s$")
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y",alpha=.18)
    ax.legend(frameon=False,loc="upper left",ncol=3,fontsize=9,handlelength=1.7)
    fig.savefig(Path(__file__).with_name("fine-cells.svg"),metadata={"Date":None})
    plt.close(fig)


if __name__=="__main__":
    if "--figure" in sys.argv:
        figure(); sys.exit()
    c=energy(10);p=Fraction(c,1<<30)
    assert c==414418944
    print(json.dumps(dict(stable_six=energy(6),stable_seven=energy(7),native_top_flat=top_flat(),stable_ten=c,total_ten=1<<30,
          failure_per_block=str(p),energy_exponent=-log2(1-float(p))/10,
          phase_identities=check_words(),matrices=ranks()),indent=2))
