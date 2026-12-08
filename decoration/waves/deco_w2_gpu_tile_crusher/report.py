import csv
import html
import math
from collections import defaultdict
from pathlib import Path
from statistics import median
from bench import fixed
from finalbench import cases

def rows(name):
    with open('logs/'+name+'.csv') as f: return list(csv.DictReader(f))
def med(data,key):return median(float(r[key]) for r in data)
def fmt(x,places=3):return f'{float(x):,.{places}f}'
numeric={(int(r['x']),int(r['z'])):r for r in rows('summary') if r['method']=='auto'}
official=numeric[5,7]
base=next(r for r in rows('summary') if r['x']=='5' and r['z']=='7' and r['method']=='native')
w1=next(r for r in rows('summary') if r['x']=='5' and r['z']=='7' and r['method']=='wave1')
finals=rows('headtohead')
official_runs=[r for r in finals if r['z']=='7']
def official_rates(m):return [float(r['checked_Gs']) for r in official_runs if r['method']==m]
native_g=median(official_rates('native'));previous_g=median(official_rates('wave1'))
with open('logs/official-summary.csv','w') as fp:
    w=csv.writer(fp)
    w.writerow('method reps checked_Gs world_Ts full_days speed_vs_native speed_vs_paired_wave1 speed_vs_published_wave1 local_score'.split())
    for m in ('native','wave1','auto','hiFreePartial60Cap7u8'):
        rates=official_rates(m);assert len(rates)==12
        g=median(rates);eff=g*32
        vals=[g,eff/1000,2**64/(eff*1e9*86400),g/native_g,g/previous_g,g/286.203439,59-math.log2(g/native_g)]
        w.writerow([m,12,*vals])
        if m=='hiFreePartial60Cap7u8':continue
        dest={'native':base,'wave1':w1,'auto':official}[m]
        dest.update(dict(zip('checked_Gs world_Ts full_days speed_vs_native speed_vs_paired_wave1 speed_vs_published_wave1 local_score'.split(),vals)))
square={}
with open('logs/compensated-summary.csv','w') as f:
    w=csv.writer(f);w.writerow('x z b kernel reps checked_Gs world_Ts full_days speed_native speed_paired_wave1 local_score'.split())
    allrows=rows('compensated-paired')
    for x,z in cases+[(1048576,0)]:
        part=[r for r in allrows if (int(r['x']),int(r['z']))==(x,z)]
        if (x,z) in ((5,7),(5,256)):
            chosen='hiFreePartial60Cap7u8' if z==7 else 'axSparse6'
            b=7 if z==7 else 6
            part=[dict(r,b=b if r['method']==chosen else '') for r in finals if int(r['z'])==z]
        data=[r for r in part if r['b']]
        assert len(data)==(12 if (x,z)==(5,7) else 6),(x,z,len(data))
        g=med(data,'checked_Gs');b=int(data[0]['b']);k=data[0]['method']
        eff=g*2**fixed(x,z);ref=32*med([r for r in part if r['method']=='native'],'checked_Gs')
        prev=med([r for r in part if r['method']=='wave1'],'checked_Gs')
        square[x,z]=[g,eff/1000,2**64/(eff*1e9*86400),eff/ref,g/prev,59-math.log2(eff/ref),b,k]
        w.writerow([x,z,b,k,len(data),*square[x,z][:6]])
with open('logs/final-coordinates.csv','w') as fp:
    w=csv.writer(fp)
    w.writerow('x z f numerical_kernel numerical_Gs compensated_kernel compensated_Gs numerical_world_Ts full_days numerical_speed_native numerical_speed_wave1 local_score'.split())
    for x,z in cases:
        r=numeric[x,z]; t=square[x,z]
        w.writerow([x,z,r['fixed_bits'],r['kernel'],r['checked_Gs'],t[7],t[0],r['world_Ts'],r['full_days'],r['speed_vs_native'],r['speed_vs_paired_wave1'],r['local_score']])
sq=square[5,7]
bounds=len(rows('bounded'))//2
rankchecks=len(rows('bounded-tiles'))+len(rows('bounded-sparse'))
audit=sum(int(r['fresh_targets']) for r in rows('audit')+rows('audit-sparse'))
assert not any(int(r['errors']) for r in rows('audit')+rows('audit-sparse'))
full=rows('full')
ms=lambda m:med([r for r in full if r['method']==m],'ms')/1000
walls=rows('wall')
wall=lambda m:med([r for r in walls if r['method']==m],'wall_s')
timing=rows('paired')
tele=rows('paired-telemetry')
clock=median(int(r[' clocks.current.sm [MHz]'].split()[0]) for r in tele if int(r[' utilization.gpu [%]'].split()[0])>=90)
rsc={r['method']:r for r in rows('resources')}
bank=rows('bank-layout')
raw=lambda method:med([r for r in bank if r['method']==method],'Gs')
R=lambda name,key:rsc[name][key]
best6=med([r for r in rows('extended') if r['method']=='hiFreePartial55Sparse6u32'],'Gs')
s=f'''# Fixed-coordinate decoration seed reversal on RTX 5080

At **(5, 7)** the fastest numerical search checked **{fmt(official['checked_Gs'])} billion candidates/s**, or **{fmt(official['world_Ts'],6)} trillion world seeds/s**. The compensated SplitMix tile independently reached **{fmt(sq[0])} billion candidates/s**. Both recovered seed **1000** for decoration seed **5504131388542975368**. The numerical kernel retains the two second mixer multiplications and screens with outputs 0 and 2. The compensated tile removes both full-width multiplications from each mix on its common path. [Four-way official timings](logs/headtohead.csv) · [Official summary](logs/official-summary.csv)

| Official case | Checked G/s | World T/s | Full days on one 5080 | Relative to paired native | Relative to paired Wave 1C | Local score |
|---|---:|---:|---:|---:|---:|---:|
| Native reference | {fmt(base['checked_Gs'])} | {fmt(base['world_Ts'])} | {fmt(base['full_days'])} | 1.000× | {fmt(base['speed_vs_paired_wave1'])}× | 59.000 |
| Wave 1C | {fmt(w1['checked_Gs'])} | {fmt(w1['world_Ts'])} | {fmt(w1['full_days'])} | {fmt(w1['speed_vs_native'])}× | 1.000× | {fmt(w1['local_score'])} |
| Wave 2 compensated, b=7 | {fmt(sq[0])} | {fmt(sq[1])} | {fmt(sq[2])} | {fmt(sq[3])}× | {fmt(sq[4])}× | {fmt(sq[5])} |
| Wave 2 numerical, default | **{fmt(official['checked_Gs'])}** | **{fmt(official['world_Ts'])}** | **{fmt(official['full_days'])}** | **{fmt(official['speed_vs_native'])}×** | **{fmt(official['speed_vs_paired_wave1'])}×** | **{fmt(official['local_score'])}** |

Against Wave 1C’s published **286.203439 G/s**, the numerical and compensated speedups are **{fmt(official['speed_vs_published_wave1'],5)}×** and **{fmt(sq[0]/286.203439,5)}×**. Each still enumerates 2⁵⁹ admissible prefixes at (5, 7). Full days extrapolate median kernel time. The local score is 59 − log₂(effective speedup over native on this card). The bounty specifies an RTX 4090 grid. [Scoring rules](../../ref/ReadMe.md) · [Wave 1C](../deco_w1_gpu_crusher/REPORT.md)

## Coordinate suite

Checked rates count admissible candidates. Effective world throughput also accounts for the **5 + min(v₂(x), v₂(z))** fixed bits. Every numerical row uses the solver’s default dispatch and block size. Each compensated row uses the kernel named in the compensated summary. [Final coordinate results](logs/final-coordinates.csv) · [Compensated results](logs/compensated-summary.csv)

| Chunk (x, z) | Fixed bits | Numerical G/s | Compensated G/s | Numerical world T/s | Full days | Effective × native | × Wave 1C |
|---|---:|---:|---:|---:|---:|---:|---:|
'''
for xy in cases:
    r=numeric[xy]
    s+=f"| {xy} | {r['fixed_bits']} | {fmt(r['checked_Gs'])} | {fmt(square[xy][0])} | {fmt(r['world_Ts'])} | {fmt(r['full_days'],4)} | {fmt(r['speed_vs_native'])} | {fmt(r['speed_vs_paired_wave1'])} |\n"
s+='''
## A high-word carry test saves one transition

Let x and z be chunk coordinates after removing their common power of two. Let f be the number of forced bits and S = (D XOR world) >> (f−1). An odd Java long is 2³²A + l, where A is the upper word of the earlier xoroshiro output and l is the signed, odd low word. For the two longs, A and B come from outputs **0 and 2**. With H = S >> 32, a true hit satisfies

    H = xA + zB + c  (mod 2^(33−f))
    c = floor((x·lA + z·lB) / 2^32)
    |c| ≤ ceil((|x|+|z|)/2).

For a state (L,Hs), let P = low32(L) + low32(Hs) + low32(L >> 17), modulo 2³². Splitting the two additions in xoroshiro128++ at bit 17 gives P − 2¹⁵A a representative in [−1, 32767]. Replacing the last term by high32(L) << 15 widens the interval to [−32768, 32767]. Summing the signed coefficient intervals and the signed-low-word carry interval therefore bounds x·PA + z·PB − 2¹⁵H. At (5,7) the carry lies within ±6. Narrower high-word moduli use the appropriate mask or an exact upper-word interval.

The fast general form evaluates P for state 0 directly. It computes P for state 2 from state 1 using t = L XOR Hs. In particular, low32(L₂ >> 17) is high32(L₁) XOR low32(t >> 17) XOR (low32(t) << 4). A numerical thread keeps the minimum unsigned interval distance over 32 rows. A warp ballot identifies lanes whose minimum passes. The warp checks all 32 rows of each such column together with the exact forward generator. This handles multiple survivors in one group. The official specialization uses literal normalized weights 5 and 7. Other small pairs use runtime weights. Single-axis kernels omit the unused output. The (5,256) dispatch uses the Wave 1C valuation-gap test on output 1 with vectorized row loads. [Filters](filters.inc) · [Dispatch and exact checks](solver.cu)

## Double-multiply-free compensated tile

At width b the raw digits P and Q lie at m=30−b and j=60−b. For a fixed folded key P XOR Q, an anchor prepares both full-width mixer products. The varying second product is the anchor plus T[d XOR t] + (T[t] << 27), with T[i] = i·M₂·2^(j−27) modulo 2⁶⁴. The last term uses only the top b+4 bits. For b=5 the first term has 28 zero low bits and 36 significant bits. A register-only implementation uses a 32×32→64 multiply-add for the low coefficient and 32-bit arithmetic for the high coefficient. The high 32 bits of M₂ still contribute. [Anchor construction](tile.inc) · [Original algebra](../deco_w1_cryptanalysis/tile.hpp)

The four-carry implementation and both lookup widths were raced for every requested b. The lookup columns use the same high-word screen and keep the untranslated anchor in registers. The common-carry column shows the fastest median in the b=3…6 scheduling trials. Shared bytes and resident warps are per 128-thread block and per SM respectively. [Bank-layout runs](logs/bank-layout.csv) · [CUDA kernel attributes](logs/resources.csv)

| b | Register G/s | One 64-bit T load G/s | 32-bit upper T load G/s | Two T loads G/s | Common-carry G/s | Shared bytes, 64-bit T | Resident warps, register / 64-bit T |
|---|---:|---:|---:|---:|---:|---:|---:|
'''
for b in range(3,7):
    pre=f'hiTile{b}'
    trials=rows('sparse');names={r['method'] for r in trials if f'Sparse{b}u' in r['method']}
    carry=max(med([r for r in trials if r['method']==m],'Gs') for m in names)
    s+=f"| {b} | {raw(pre+'Reg'):.1f} | {raw(pre+'Sm'):.1f} | {raw(pre+'Hi'):.1f} | {raw(pre+'Dual'):.1f} | {carry:.1f} | {int(R(pre+'Sm','smem_bytes')):,} | {R(pre+'Reg','warps_per_sm')} / {R(pre+'Sm','warps_per_sm')} |\n"
s+=f'''
The 128-thread block holds four independent b=5 tiles, giving 6,144 bytes of translated anchors plus 4,096 bytes of T. At b=5, modeled 64-bit T requests took an average **2.36 and 2.44 bank wavefronts per 128-byte phase** for the two mixes. The simulator counts distinct words per bank and collapses broadcasts. The XOR bank permutation increased modeled conflicts. Hardware profiling counters were restricted. [Bank model](banks.py) · [Modeled transactions](logs/banks.csv) · [NVIDIA shared-memory guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#shared-memory-and-memory-banks)

**One translated carry class changes the result.** The six bits of G immediately below bit 30 are all ones. For b≤6 the translated P offset is therefore zero or 2ᵇ−1. In the latter case only P=0 misses the common carry. Each lane holds its untranslated anchor and loads a packed translated anchor from two shared rows. The exceptional P row receives an independent exact screen and verification, and is excluded from the common path’s hit output. For b=7 the exceptional prefix has one or two rows. Its cost is included in every timing. The common path folds the anchor-dependent top correction into setup and shares the q-dependent correction across the two mixes. At low f the high-word target bits do not touch either digit and stay constant for the tile. [CUDA implementation](sparse.inc)

The final seven-bit kernel caps allocation at 40 registers per thread and fits six 256-thread blocks per SM. Its shared anchors use 8,192 bytes. The uncapped generic seven-bit kernel used 42 registers, five blocks per SM and reached {med([r for r in rows('compensated-paired') if r['x']=='5' and r['z']=='7' and r['b']],'checked_Gs'):.3f} G/s. [Occupancy tuning](logs/occupancy-cap.csv)

The original four-carry, register-only b=6 layout measured {raw('hiTile6Reg'):.1f} G/s. Packing 16-byte anchors reached {fmt(med([r for r in rows('diagonal') if r['method']=='hiDiag6Reg16'],'Gs'),1)} G/s in tuning. The common-carry b=6 implementation reached **{fmt(best6,1)} G/s**, and the seven-bit finalist reached **{fmt(sq[0])} G/s** in independently counterbalanced runs. For b≤6, preparing 3·2ᵇ anchors uses 6·2ᵇ full-width multiplications. At most 2ᵇ exceptional seeds add four each before rare verification. The b=7 bound is 14·2ᵇ, against 4·2²ᵇ for direct evaluation. [Packed anchors](diagonal.inc) · [Common-carry tuning](logs/sparse.csv) · [Seven- and eight-bit tuning](logs/extended.csv)

## Blackwell measurements

One physical RTX 5080, 84 SMs, CUDA 13.5.37 and driver 620.73.04. The numerical winner uses **40 registers, zero spills, 8,192 shared bytes and 48 resident warps per SM**. Its normal reject path has **1,662 static SASS instructions for 32 candidates** (51.94 per candidate), including 16 aligned 128-bit shared loads. Wave 1C used 139 per two candidates (69.5 per candidate). Explicit final XOR-shift fusion, half-width window projections, transposed row digits, shared lookup permutations, multiplication lowering, block geometry and group rescans have recorded trials. [Winner SASS](logs/winner.sass) · [Compensated SASS](logs/sparse-cap7.sass) · [Counts and loop addresses](logs/sass-counts.csv) · [PTXAS](logs/solver.ptxas) · [Fusion](logs/high-first.csv) · [Windows](logs/windows.csv) · [Multiply scheduling](logs/mul-schedule.csv) · [Output projections](logs/partials.csv)

Every reported throughput sample scans **2³⁶ candidates**. The final official race counterbalances all four implementations in a Williams design with 12 samples per implementation. The coordinate suites rotate all six orders of native, Wave 1C and the chosen kernel over low, middle and high starts. Each nonofficial coordinate median uses six samples per implementation. Native uses the verbatim upstream kernel and its 512-thread launch geometry. CUDA-event time includes setup kernels, filtering and exact matching. The median busy-clock sample was {clock:,} MHz under normal display load. At equal f, paired numerical runs cover the same worlds. At higher f, equal candidate counts cover different numbers of worlds. A compensated rank interval covers a sparse set, and its equal-count reference timing measures throughput on numerical prefixes. The independent bounded hit-set checks compare identical sets in both orders. Fresh processes on the official CLI gave median wall times of {wall('native'):.4f} s native, {wall('wave1'):.4f} s Wave 1C and {wall('auto'):.4f} s Wave 2. [Four-way driver](headtohead.py) · [Coordinate driver](finalbench.py) · [Compensated driver](squarebench.py) · [Wall timings](logs/wall.csv) · [Telemetry](logs/paired-telemetry.csv)

## Verification

* All {bounds} original numerical world intervals matched both native and Wave 1C. They include 1000, ragged shards, both bit-30 seams, the unsigned endpoints, addition wrap, axes, the origin, random signed coordinates and empty cases. Every planted target came from the upstream C++ binary built with wrapping arithmetic. [Bounded hits](logs/bounded.csv)
* {rankchecks} sparse comparisons matched independent bit-by-bit rank decoding and the original CUDA compute_ab on identical bounded sets. Both planted and empty cases are included. [Four-carry and packed tiles](logs/bounded-tiles.csv) · [Common-carry tiles](logs/bounded-sparse.csv)
* Device audits checked **{audit:,} candidate-specific forward targets with zero discrepancies**. They compare mixer states, forced suffixes, filter acceptance and forward values. Tile audits also check the rank round trip. [Audit implementation](audit.cu) · [Device counts](logs/audit.csv) · [Common-carry device counts](logs/audit-sparse.csv)
* At (1048576,0), seven complete 2⁶⁴-world sweeps agreed across the upstream compute_ab enumerator, Wave 1C and each Wave 2 method. Target **2207849204452164584** has exactly **1000** and **13679534927396209640**. The other targets yield zero, one, two or four answers. Median whole-domain kernel times were {ms('wave1'):.3f} s for Wave 1C, {ms('auto'):.3f} s for the numerical solver and {ms('hiXSparse5'):.3f} s for the common-carry tile. [Complete answer sets](logs/full.csv)

## Running

```sh
./build.sh refs
./build.sh
./build.sh audit
build/solver 5504131388542975368 5 7 0 68719476736
build/solver 5504131388542975368 5 7 0 68719476736 hiFreePartial60Cap7u8
build/solver 2207849204452164584 1048576 0
build/audit 28
build/audit sparse 28
python -B verify.py numeric squares sparse full
python -B finalbench.py
python -B squarebench.py
python -B headtohead.py
```

The default interval is a numerical admissible-prefix interval. Omitting bounds requests the whole domain. Explicit Tile, Diag, Sparse, Ext and Cap methods use tile ordinals. Their lowest b bits are raw P, the next b bits are raw Q, and the remaining bits pack the other world-prefix positions in increasing order. Partition the same ordinal convention across workers. Partially covered tiles run an exact edge kernel. Output buffer overflow triggers subdivision and re-enumeration. All printed seeds are unsigned 64-bit world seeds. [Solver](solver.cu) · [Verification driver](verify.py)
'''
Path('REPORT.md').write_text(s)
labels=[('Native reference',float(base['checked_Gs'])),('Wave 1C',float(w1['checked_Gs'])),('Compensated tile',sq[0]),('Wave 2 numerical',float(official['checked_Gs']))]
bars='\n'.join(f'<div class="row"><span>{html.escape(k)}</span><div class="bar" style="width:{v/4:.1f}%;background:var(--chart-{i+1})"></div><b>{v:.1f}</b></div>' for i,(k,v) in enumerate(labels))
Path('rates.html').write_text('<!doctype html><html><meta charset="utf-8"><style>h3{font-size:16px;margin:0 0 12px}.row{display:grid;grid-template-columns:minmax(108px,24%) 1fr 46px;gap:6px;align-items:center;height:27px;font-size:13px}.bar{height:13px;border-radius:2px}b{font-variant-numeric:tabular-nums;text-align:right}</style><h3>RTX 5080 at (5, 7) · billion candidates per second</h3>'+bars+'</html>')
