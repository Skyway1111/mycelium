"""Direct four-bit proof certificate, exponents in n/64 units, and native work totals."""
from itertools import combinations_with_replacement, product
from math import log2
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent


def signatures(lanes):
    D = 16
    best = None
    # Negating a limb increments both complements by the negative displacement.
    # Permuting the reference limb is a bijection on the mask tuples.
    for delta in combinations_with_replacement(range(D//2+1), lanes):
        hit = set()
        for left in product(range(D), repeat=lanes):
            right = tuple((x+d)%D for x,d in zip(left,delta))
            masks = tuple(x^left[0] for x in left[1:])+tuple(x^right[0] for x in right[1:])
            hit.add(masks+tuple(y<x for x,y in zip(left,right)))
        best = max(best or (0,()), (len(hit),delta))
    return best


def envelope(k, width, b2, b3):
    e2 = -log2(b2 / 2**(2*width))/width
    e3 = -log2(b3 / 2**(3*width))/width
    return 34 + (2-e3)*min(k,10) + (2-e2)*max(0,k-10)


def figure():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    matplotlib.rcParams.update({"font.size":10,"svg.fonttype":"none","svg.hashsalt":"w12b"})
    ks=[10+1.37*i/200 for i in range(201)]
    build=[]; reports=[]
    for k in ks:
        d=2*k; c=d-10; u=log2(15/4)
        v=(64-d+10*u-log2(10)*c)/(log2(36)+u)
        build.append(log2(10)*c+log2(36)*v)
        reports.append(envelope(k,11,746518,6323599352))
    fig,ax=plt.subplots(figsize=(6.9,3.45),layout="constrained")
    ax.axhline(56.5,color="#4c5866",linestyle=":",lw=1.7,label="Universal benchmark")
    ax.plot(ks,[max(e,34+2*k) for e,k in zip(build,ks)],color="#c27b30",linestyle="--",
            lw=2.1,label="Enumerating all witnesses")
    ax.plot(ks,[max(e,h) for e,h in zip(build,reports)],color="#066b75",lw=2.7,
            label="Signed block representatives")
    ax.set(xlabel="Physical cut, 64k/n",ylabel="Global exponent, in units of n/64",
           xlim=(9.99,11.39),ylim=(54.85,56.9))
    ax.set_xticks([10,10.25,10.5,10.75,11,11.25,11.37],
                  ["10","10.25","10.5","10.75","11","11.25","11.37"])
    ax.set_yticks([55,55.5,56,56.5]);ax.grid(axis="y",alpha=.17)
    ax.spines[["right","top"]].set_visible(False)
    ax.legend(loc="lower left",bbox_to_anchor=(-.015,1.0),ncol=2,frameon=False,fontsize=9)
    fig.savefig(HERE/"exponents.svg",metadata={"Date":None})
    plt.close(fig)


def main():
    b2,b3 = (signatures(e)[0] for e in (2,3))
    assert (b2,b3)==(178,4008)
    verified = [json.loads(s) for s in (HERE.parent/'xsetseed_astra_w11_fulltile'/'signed.jsonl').read_text().splitlines()]
    cert = {r['lanes']:r['max_images'] for r in verified if r['r']==11}
    assert cert=={2:746518,3:6323599352}
    print(json.dumps(dict(four_bit_maxima=[b2,b3],eleven_bit_maxima=cert)))
    l2,l3,probe=log2(10),log2(36),log2(15/4)
    for k in (10,11,11.37):
        d=2*k
        c=d-10
        v=(64-d+probe*10-l2*c)/(l3+probe)
        build=l2*c+l3*v
        H=envelope(k,11,cert[2],cert[3])
        weak=envelope(k,4,b2,b3)
        row=dict(k=k,break_even=2-7.5/k,exhaustive_grid=3-15/k,table_bits=c+v,
                 compile=build,queries=64-d+probe*(10-v),certified_reports=H,
                 four_bit_reports=weak,global_exponent=max(build,H),
                 uncompressed_reports=34+d)
        print(json.dumps(row))
    for d in (20,21,22,22.74):
        v=(56.5-l2*(d-10))/l3
        rank_ceiling=56.5-64+2*d-probe*(10-v)
        print(json.dumps(dict(d=d,build_and_query_rank_ceiling=rank_ceiling)))
    for file in ('native.jsonl','wave5.jsonl','deep.jsonl','carry.jsonl'):
        if not (HERE/file).exists():
            continue
        for r in map(json.loads,(HERE/file).read_text().splitlines()):
            if r['n']!=64:
                continue
            k=r['k']
            print(json.dumps(dict(k=k,kind=r['kind'],family=r['family'],planted=r['planted'],
                                  requested_units=2**(1.65*k),break_even_units=2**(2*k-7.5),
                                  queries=r['probes'],search_comparisons=r['search_comparisons'],
                                  sort_comparisons=r['table_comparisons']+r['probe_build_comparisons'],
                                  grid_lookups=r['lookups'],carry_keys=r.get('carry_keys'))))

if __name__=='__main__':
    if '--figure' in sys.argv:
        figure()
    else:
        main()
