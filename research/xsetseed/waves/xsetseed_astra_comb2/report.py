from collections import defaultdict
import csv
import json
import math
import re
from pathlib import Path
import statistics as st
from experiment import ROOT
def load(name):
    p=ROOT/(name+'.jsonl')
    return [json.loads(l) for l in p.open() if l.strip()] if p.exists() else []
suites='baseline extended compare scaling branch dynamic slices wide fullwidth full64 ablate orientation uniform cadical_long cadical20 wordcut cover guided focus ipasir incremental stern deep64 root28 reasons interval checked64 up_long observed'.split()
data=[dict(suite=s,**r) for s in suites for r in load(s) if 'error' not in r]
errs=[(s,r) for s in suites for r in load(s) if 'error' in r]
assert not errs,errs
fields=['suite','n','trial','target','backend','basis','extra','branch','depth','free','slice','sample','fixed','values','cap','complete','solutions','oracle','seconds','cpu','build','conflicts','decisions','propagations','rss_kib','vars','clauses','xors','cubes_done','nodes','leaves','automaton_calls','external_conflicts','bc_conflicts','automaton_units','external_gauss_units','probes','cut_blocked','cut_open','cut_seconds','word_evaluations','cut_free','weights','callbacks','external_gauss_calls','automaton_conflicts','gauss_conflicts','model_rejects','reason_requests','gj_assignments','gj_rollbacks','columns_rebuilt','columns_reused','removed_reason_literals','minimized_reasons','reason_tests']
with (ROOT/'measurements.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader()
    for r in sorted(data,key=lambda r:(r['suite'],r['n'],r['trial'],r['backend'],r['basis'],r['extra'],r['branch'])):
        r.setdefault('target','planted');writer.writerow({k:json.dumps(v) if isinstance(v,list) else v for k,v in r.items()})
ref={(r['n'],r['trial']):r for r in load('reference') if r['free'] is None}
for r in data:
    if r['complete'] and r.get('free') is None and r['target']=='planted' and (r['n'],r['trial']) in ref:
        assert sorted(r['solutions'])==ref[r['n'],r['trial']]['solutions'],r
def med(rs,k):return st.median(r[k] for r in rs)
def num(v):return f'{v:,.0f}'
def sec(v):return f'{v:,.3f}'
def table(cols,rows):
    return '\n'.join(['| '+' | '.join(cols)+' |','| '+' | '.join(['---']*len(cols))+' |',*['| '+' | '.join(map(str,row))+' |' for row in rows]])
def best(key='default'):
    rs=[r for r in data if (r['suite'] in ('baseline','extended') if key=='default' else r['backend']=='cadical' and r['basis']=='rref' and r['extra']=='base' and r['free'] is None and r['target']=='planted')]
    out={}
    for r in rs:
        i=(r['n'],r['trial']);old=out.get(i)
        if old is None or (r['complete'],r['cpu'])>(old['complete'],old['cpu']):out[i]=r
    return out
bas=best();cad=best('cadical')
widths=range(12,25,2)
panel=[n for n in widths if all((n,t) in bas and bas[n,t]['complete'] for t in (1,2))]
p3=[n for n in widths if all((n,t) in bas and bas[n,t]['complete'] for t in (0,1,2))]
def panelmed(n,k,trials=(1,2)):return med([bas[n,t] for t in trials],k)
def fit(ns,k,trials=(1,2)):
    return st.linear_regression(ns,[math.log2(panelmed(n,k,trials)) for n in ns]).slope
def piece(a,b,k,trials=(1,2)):return math.log2(panelmed(b,k,trials)/panelmed(a,k,trials))/(b-a)
def slopegrid():
    spans=[('OLS '+str(panel[0])+'–'+str(panel[-1]),[fit(panel,k) for k in stats])]
    for a,b in [(12,16),(16,20),(20,22),(20,24),(22,24)]:
        if a in panel and b in panel:spans.append((f'{a}–{b}',[piece(a,b,k) for k in stats]))
    return table(['Widths','Conflicts','Decisions','Propagations','Wall time','CPU time'],[[l,*[f'{v:.5f}' for v in vals]] for l,vals in spans])
stats=['conflicts','decisions','propagations','seconds','cpu']
nmax=panel[-1];anchor=panelmed(nmax,'seconds')
gpu=[r for r in load('gpu') if r['bits']==30]
rate=st.median(r['median_seeds_s'] for r in gpu if r['first']==8)
stated=465e9
alpha55=math.log2((2**55/stated)/anchor)/(64-nmax)
alpha64=math.log2((2**64/stated)/anchor)/(64-nmax)
def pairrows(mapping):
    return [[n,t,'UNSAT' if r['complete'] else 'cap',len(r['solutions']),num(r['conflicts']),num(r['decisions']),num(r['propagations']),sec(r['seconds']),sec(r['cpu'])] for (n,t),r in sorted(mapping.items()) if n<=24]
def ablation(names,suite_set):
    rows=[]
    for label,pred in names:
        rr=[r for r in data if r['suite'] in suite_set and pred(r) and r['free'] is None and r['trial'] in (0,1)]
        if not rr:continue
        cells=[]
        for n in widths:
            records={}
            for r in rr:
                if r['n']==n:
                    t=r['trial']
                    if t not in records or (r['complete'],r['cpu'])>(records[t]['complete'],records[t]['cpu']):records[t]=r
            q=list(records.values());complete=[r for r in q if r['complete']]
            if len(complete)==2:cells.append(f"{num(med(q,'conflicts'))} / {sec(med(q,'seconds'))}")
            elif q:cells.append(f'{len(complete)}/{len(q)} complete')
            else:cells.append('—')
        rows.append([label,*cells])
    return table(['Configuration',*map(str,widths)],rows)
enc=[('CMS Gaussian RREF',lambda r:r['backend']=='gauss' and r['extra']=='base' and r['basis']=='rref'),('CMS Gaussian light basis',lambda r:r['backend']=='gauss' and r['extra']=='base' and r['basis']=='light'),('CMS Gaussian RREF + light',lambda r:r['backend']=='gauss' and r['extra']=='base' and r['basis']=='hybrid'),('CMS differential carries',lambda r:r['backend']=='gauss' and r['extra']=='carry'),('CMS inverse redundant',lambda r:r['extra']=='inverse'),('CMS both differential intervals',lambda r:r['extra']=='carryinterval'),('CaDiCaL CNF RREF',lambda r:r['backend']=='cadical'),('CMS native XOR, GJ disabled',lambda r:r['backend']=='nogauss'),('CMS Gaussian original dense rows',lambda r:r['backend']=='gauss' and r['basis']=='raw')]
dyn=[('Lookahead, core clauses',lambda r:r['backend']=='lookahead'),('Lookahead + external carry DP and GJ',lambda r:r['backend']=='native')]
heur=[(x,lambda r,x=x:r['branch']==x) for x in ['low','high','ymid','carry','xh']]
orient=[(x,lambda r,x=x:r['extra']==x) for x in ['backward','center','meet']]
roots=[r for r in data if r['suite']=='fullwidth'];rootrows=[]
for r in sorted(roots,key=lambda r:(r['trial'],r['backend'],r['extra'],r['basis'])):
    rootrows.append([r['trial'],f"{r['backend']} / {r['extra']} / {r['basis']}",num(r['conflicts']),num(r['decisions']),num(r['propagations']),sec(r['cpu']),f"{r['rss_kib']/1024:.1f}"])
hulls=load('hull');hull_table=[]
for f in [1,2,3,4,5,6,7,8,12]:
    q=[r for r in hulls if r['free']==f];tot=sum(r['samples'] for r in q)
    h=[int(z) for r in q for z in r['pair_rank']]
    hull_table.append([f,tot,f"{sum(r['unknown_bits_sum'] for r in q)/tot:.1f}",sum(r['unknown_rank'].get('64',0) for r in q),f'{min(h)}–{max(h)}',sum(r['hull_rank'].get('64',0) for r in q)])
limited=[r for r in data if r['suite'] in ('slices','wide') and r['basis']=='rref' and r['sample']>=0]
slice_rows=[]
for n in [22,24,26,28,64]:
 for f in [8,12,16]:
    q=[r for r in limited if r['n']==n and r['free']==f];ok=[r for r in q if r['complete']]
    if q:slice_rows.append([n,f,f'{len(ok)}/{len(q)}',sec(med(q,'seconds')),num(med(q,'conflicts')),num(med(q,'decisions')),num(med(q,'propagations'))])
def count(o,k):return sum(r.get(k,0) for r in o)
allstat=[r for r in data if r['suite'] in ('dynamic','focus') and r['backend']=='native' and r['n']<=20];aused=count(allstat,'automaton_units')
f24=load('reference');cpu24=st.median((1<<24)/r['seconds'] for r in f24 if r['n']==24)
arch=bas[20,1]
perconf=arch['seconds']/arch['conflicts']
xt=math.log2(stated*anchor)+fit(panel,'seconds')*(64-nmax)
lo20=min(bas[20,t]['seconds']/bas[20,t]['conflicts'] for t in range(3));hi20=max(bas[20,t]['seconds']/bas[20,t]['conflicts'] for t in range(3))
guided_text=''
if (ROOT/'guided.jsonl').exists():guided_text='\n'+ablation([('Differential-first DP',lambda r:r['branch']=='delta'),('Carry-first DP',lambda r:r['branch']=='carry')],{'guided'})+'\n'
covers=[r for r in data if r['suite']=='cover'];cover_rows=[]
for n in widths if not covers else (12,14,16,18,20,22,24,26,28):
 for engine in ('gauss','cadical'):
    q=[r for r in covers if r['n']==n and r['backend']==engine]
    if len(q)!=2 or not all(r['complete'] for r in q):continue
    cover_rows.append([n,engine,min(r['cut_free'] for r in q),f"{min(r['word_evaluations'] for r in q):,}–{max(r['word_evaluations'] for r in q):,}",num(med(q,'conflicts')),num(med(q,'decisions')),num(med(q,'propagations')),sec(st.median(r['cut_seconds']+r['seconds'] for r in q))])
def matched_runs(predicate,tmax=20):
    out={}
    for r in data:
        if r['n']>tmax or r['trial'] not in (0,1) or not predicate(r) or r['free'] is not None or r['target']!='planted':continue
        if r['complete']:out[r['n'],r['trial']]=r
    return out
def trend(label,predicate):
    q=matched_runs(predicate)
    w=[n for n in range(12,21,2) if (n,0) in q and (n,1) in q]
    if len(w)<2:return [label,'—','—','—']
    def sl(k):return st.linear_regression(w,[math.log2(med([q[n,0],q[n,1]],k)) for n in w]).slope
    return [label,', '.join(map(str,w)),f"{sl('conflicts'):.5f}",f"{sl('seconds'):.5f}"]
scopes=[
 ('CMS RREF',lambda r:r['backend']=='default' and r['suite']=='baseline'),
 ('CMS light',lambda r:r['backend']=='gauss' and r['basis']=='light' and r['extra']=='base'),
 ('CMS redundant light',lambda r:r['backend']=='gauss' and r['basis']=='hybrid' and r['extra']=='base'),
 ('CMS differential carries',lambda r:r['backend']=='gauss' and r['extra']=='carry'),
 ('CMS inverse redundant',lambda r:r['backend']=='gauss' and r['extra']=='inverse'),
 ('CMS both differential intervals',lambda r:r['backend']=='gauss' and r['extra']=='carryinterval'),
 ('CMS external carry / lookahead',lambda r:r['backend']=='native' and r['branch']=='none' and r['depth']==6),
 ('CMS differential-first',lambda r:r['backend']=='native' and r['branch']=='delta'),
 ('CaDiCaL ordinary CNF',lambda r:r['backend']=='cadical' and r['extra']=='base'),
 *[(e,lambda r,e=e:r['backend']==e) for e in ('up-linear','up-observed','up-full','up-sparse','up-incremental','up-reasons')]
]
upnames=[(label,lambda r,e=e:r['backend']==e) for label,e in [
('CaDiCaL + public Gaussian rows','up-linear'),('Same watched interface, GJ only','up-observed'),('CaDiCaL + Gaussian rows + full carry DP','up-full'),('CaDiCaL + Gaussian rows + carry DP every 16 changes','up-sparse'),('CaDiCaL + reversible GJ + cached carry columns','up-incremental'),('Reversible + shorter carry reasons','up-reasons')]]
updata=[r for r in data if r['suite'] in ('ipasir','incremental','reasons','up_long','observed') and r['n']==16 and r['trial']==0]
upstats=table(['Engine, 16-bit trial 0','Conflicts','DP calls','DP unit candidates','DP conflicts','GJ unit candidates','GJ conflicts','Requested reasons','CPU s'],[
 [r['backend'],num(r['conflicts']),num(r['automaton_calls']),num(r['automaton_units']),num(r['automaton_conflicts']),num(r['external_gauss_units']),num(r['gauss_conflicts']),num(r['reason_requests']),sec(r['cpu'])] for r in updata])
uniform=[r for r in data if r['suite']=='uniform']
ur=table(['Bits','Trial','End','Solutions','Conflicts','Wall s'],[[r['n'],r['trial'],'UNSAT' if r['complete'] else 'cap',len(r['solutions']),num(r['conflicts']),sec(r['seconds'])] for r in uniform])
ss=[r for r in data if r['suite']=='stern' and (r['sample']==0 or r['free'] is None)]
stern_table=table(['Basis, trial 1','Free bits','End','Conflicts','Wall s'],[[r['basis'],r['free'] or 64,'UNSAT' if r['complete'] else 'cap',num(r['conflicts']),sec(r['seconds'])] for r in ss])
primary18=matched_runs(lambda r:r['backend']=='gauss' and r['extra']=='base' and r['basis']=='rref')
carry18=matched_runs(lambda r:r['backend']=='gauss' and r['extra']=='carry' and r['basis']=='rref')
def ratio(a,b,k,n):return med([a[n,t] for t in (0,1)],k)/med([b[n,t] for t in (0,1)],k)
rfc=ratio(carry18,primary18,'conflicts',18);rft=ratio(carry18,primary18,'seconds',18)
deep=load('deep64')
deep_rates=[r['conflicts']/r['seconds'] for r in deep]
deepcost=st.median(deep_rates) if deep_rates else float('nan')
cap64=deepcost*(2**55/stated)
capalpha=math.log2(cap64/panelmed(nmax,'conflicts'))/(64-nmax)
c28=[r for r in covers if r['n']==28]
frac=min(r['word_evaluations']/2**28 for r in c28) if c28 else 0.
def widebasis():
    out=[]
    for trial in (0,1):
        for basis in (('rref','light','hybrid') if trial==0 else ('rref','stern','sternhybrid')):
            q=[r for r in data if r['n']==64 and r['trial']==trial and r['basis']==basis and r['free']==8 and r['slice']=='high' and r['suite'] in ('slices','stern')]
            if q:out.append([trial,basis,min(min(r['weights']) for r in q),max(max(r['weights']) for r in q),len(q),num(med(q,'conflicts')),sec(med(q,'seconds'))])
    return table(['Trial','Basis','Minimum row weight','Maximum row weight','Cubes','Median conflicts','Median wall s'],out)
matched_one={(r['n'],r['trial']):r for r in load('matched_one') if r['complete']}
common=[n for n in panel if all((n,t) in matched_one for t in (1,2))]
def onemed(n,k):return med([matched_one[n,t] for t in (1,2)],k)
onetrend=[st.linear_regression(common,[math.log2(onemed(n,k)) for n in common]).slope for k in ('conflicts','seconds')]
one24=[n for n in range(12,25,2) if all((n,t) in matched_one for t in (1,2))]
one24s=[st.linear_regression(one24,[math.log2(onemed(n,k)) for n in one24]).slope for k in ('conflicts','seconds')]
lateone=[math.log2(onemed(26,k)/onemed(24,k))/2 for k in ('conflicts','seconds')] if all((26,t) in matched_one for t in (1,2)) else [float('nan')]*2
one_table=table(['Bits','Paired one-round conflicts','Paired full conflicts','One-round wall s','Full wall s','Full / one-round time'],[
 [n,num(onemed(n,'conflicts')),num(panelmed(n,'conflicts')),sec(onemed(n,'seconds')),sec(panelmed(n,'seconds')),f"{panelmed(n,'seconds')/onemed(n,'seconds'):.2f}×"] for n in common])
upper={}
for t in (1,2):
    r=bas.get((24,t))
    if r:upper[t]=r
bounds24=''
if 24 not in panel and len(upper)==2:
    vals=[math.log2(med(list(upper.values()),k)/panelmed(20,k))/4 for k in ('conflicts','seconds')]
    allowed24=math.log2((2**55/stated)/med(list(upper.values()),'seconds'))/40
    bounds24=f'With a censored 24-bit endpoint the recorded runs give a 20–24 lower bound of {vals[0]:.5f} for the paired conflict slope and {vals[1]:.5f} for the time slope. Even using the observed 24-bit time lower bound as an anchor, reaching the supplied-rate budget permits a subsequent time slope no greater than {allowed24:.4f}.'
pertrial24=table(['Trial','24-bit status','20→24 conflict slope','20→24 wall slope','Models found / independent truth'],[
 [t,'UNSAT' if upper[t]['complete'] else 'capped',('' if upper[t]['complete'] else '≥')+f"{math.log2(upper[t]['conflicts']/bas[20,t]['conflicts'])/4:.5f}",
  ('' if upper[t]['complete'] else '≥')+f"{math.log2(upper[t]['seconds']/bas[20,t]['seconds'])/4:.5f}",
  f"{len(upper[t]['solutions'])}/{len(ref[24,t]['solutions'])}"] for t in sorted(upper)])
focus22=table(['Trial','22-bit configuration','End','Conflicts','Decisions','Propagations','Wall s'],[
 [r['trial'],r['backend']+' / '+r['extra'],'UNSAT' if r['complete'] else 'cap',num(r['conflicts']),num(r['decisions']),num(r['propagations']),sec(r['seconds'])]
 for r in sorted([*([bas[22,t] for t in (1,2)]),*[z for z in data if z['suite']=='focus' and z['n']==22]],key=lambda z:(z['trial'],z['backend']))])
doc=f"""# Two-round xSetSeed reversal with native XOR-CDCL and coupled carry propagation

**Verdict.** No tested solver demonstrated the $2^{{55}}$ GPU-seed-equivalent target. On the same two independent full-rank matrix trials at each completed width from 12 through {nmax}, CryptoMiniSat's fitted conflict exponent was **{fit(panel,'conflicts'):.5f}** and its fitted wall-time exponent was **{fit(panel,'seconds'):.5f}**. At the {nmax}-bit median of **{anchor:,.2f} seconds**, reaching $2^{{55}}$ at 64 bits would require a subsequent wall-time exponent at most **{alpha55:.4f}** under the supplied 465-billion-seeds/s calibration. Beating the full $2^{{64}}$ GPU scan allows **{alpha64:.4f}**. These thresholds quantify the improvement a full-width implementation would need.

At 24 bits, **{sum(r['complete'] for (n,t),r in bas.items() if n==24)}/{sum(n==24 for n,t in bas)}** unrestricted CryptoMiniSat matrix trials and **{sum(r['complete'] for (n,t),r in cad.items() if n==24)}/{sum(n==24 for n,t in cad)}** unrestricted CaDiCaL trials reached terminal UNSAT. Carry-guided positive-cover runs completed through 28 bits after explicit word enumeration. The tables give each solver cap and scope.

A 64-bit test identifies the obstruction more directly. With two free seed bits, a perfect propagator for individual output bits left a full-rank unknown-column system on every one of 3,072 sampled cubes. With seven free bits, even the exact affine hull of the syndromes had rank 64 on every sampled cube. Ordinary Gaussian elimination cannot reject any target on a full-rank projected cube using that information alone.

![Paired wall-time and conflict scaling](scaling.png)

## Exact model and verification

All arithmetic is modulo $2^n$. The two inputs are $u$ and $u+G$. Each branch computes $v=A_a(u)$, $y=K_1v$, $w=A_b(y)$, $x=K_2w$, where $A_s(q)=q\\oplus(q\\gg s)$. The common output constraint is $M'_Lx_L\\oplus M'_Hx_H=t$. The final xorshift has already been folded into the supplied linear map. We used $a=\\lfloor(30n+32)/64\\rfloor$, $b=\\lfloor(27n+32)/64\\rfloor$, and the low $n$ bits of the actual constants at every width. $G=$ `9e3779b97f4a7c15`, $K_1=$ `bf58476d1ce4e5b9`, $K_2=$ `94d049bb133111eb` in hexadecimal.

Trial 0 reproduces Way 2's matrix generator, conditioned on invertibility of both halves. Trials 1 and 2 draw a uniform binary $n$ by $2n$ matrix conditional only on total row rank $n$. Each ordinary target comes from a planted seed. The separate uniform-target control maps a uniform independent $2n$-bit string through the full-rank matrix, making the RHS uniform even for unattainable targets. Three full scalar scans at every even width 12–28 supply independent truth sets, including 28-bit comparisons in the audit. The 64-bit reference runs scan $2^{{24}}$-seed slices. At full arithmetic width a separate {len(load('checked64'))}-run set checks planted and independent 4- and 6-free-bit cubes, including trial 2 with both matrix halves singular. {sum(r['complete'] for r in load('checked64'))} of those runs finished, all agreeing with direct enumeration. [64-bit backend checks](checked64.jsonl) Every reported model was checked by direct integer arithmetic. Complete runs block each distinct seed and continue to UNSAT. The benchmark rejects answer-set discrepancies on its in-process checks and on the independent grid audit. [Exact circuit and instances](experiment.py) · [Independent C++ oracle](oracle.cpp) · [Truth sets and half-ranks](reference.jsonl)

All solver runs use one thread on a Ryzen 7 7800X3D. Configurations and trials ran concurrently with other research. The CSV separates solve wall time, CPU time and Python formula construction. C++ input parsing and API insertion precede the solve timer. Exact counters are cumulative through terminal UNSAT or the stated cap. A capped job is a lower bound on that particular run's work. CaDiCaL 1.9.5 uses a 2,500-conflict-budget loop to check the CPU deadline. CryptoMiniSat 5.18.1 uses its native CPU limit. The interpretation of these counters and times depends on the hardware and solver. [Every exact counter, model, cap and time](measurements.csv) · [Independent result audit](audit.py) · [Audit totals](audit.json)

## Complete root enumeration and scaling

The table uses the longest measurement or a completion for each matrix. “Cap” records a censored run. The displayed fits use trials 1 and 2 together only at widths where both completed. The three-trial panel is reported separately to show sensitivity to the matrix ensemble.

{table(['Bits','Trial','End','Models','Conflicts','Decisions','Propagations','Wall s','CPU s'],pairrows(bas))}

{slopegrid()}

{bounds24}

{pertrial24}

With all three trials together through {p3[-1]}, conflict/time OLS is **{fit(p3,'conflicts',(0,1,2)):.5f} / {fit(p3,'seconds',(0,1,2)):.5f}**. Individual paired-panel endpoint slopes are {', '.join(f"{piece(panel[0],panel[-1],'conflicts',(t,)):.4f}" for t in (1,2))} for conflicts. All slopes use base-2 logarithms, medians taken before logging and an unweighted fit. Two or three matrices per width cannot identify an asymptotic exponent. The original one-round solver reported 0.70488 / 0.77470 through 24 bits on a different instance family. The next subsection controls for the matrix and the planted target. [Prior one-round report](../xsetseed_astra_way1/REPORT.md) · [Root results](baseline.jsonl) · [Extended runs](extended.jsonl)

### Matched one-round control

For each full instance, I computed the planted intermediate difference $Q=y_H-y_L$ and supplied it to the one-round solver. The matrix, RHS, target encoding, solver, and planted trajectory remain identical. The one-round solver enumerates arbitrary $y_L$ with $y_H=y_L+Q$ and therefore has a different set of candidate solutions. Every one-round result was verified against its own direct arithmetic scan. This controls for the matrix ensemble and measures the value of being given the intermediate difference. On the same jointly completed widths its conflict/time slopes were **{onetrend[0]:.5f} / {onetrend[1]:.5f}**. [Matched control](one_round.py) · [Exact one-round counters](matched_one.jsonl)

{one_table}

The matched one-round control also completed both 24- and 26-bit trials. Its 12–24 slopes were **{one24s[0]:.5f} / {one24s[1]:.5f}** for conflicts and time. Its 24–26 endpoint slopes were **{lateone[0]:.5f} / {lateone[1]:.5f}**. Both 28-bit trials reached their 200 CPU-second caps.

### CaDiCaL 1.9.5 on the same forward RREF circuit

{table(['Bits','Trial','End','Models','Conflicts','Decisions','Propagations','Wall s','CPU s'],pairrows(cad))}

## Encodings, online elimination and branching

Each shift uses native XOR equations. Constant multiplication places shifted input words in bit columns and compresses groups with full/half adders. A sum is a native parity and each carry is the majority of its inputs. Final overflows are discarded. CaDiCaL receives an equisatisfiable CNF decomposition of each XOR. The inverse-redundant variant adds all four backward products, two per branch. The separate orientation experiments keep exactly one product relation per stage and use inverse right-shift XORs where required. “Backward” starts at both output words, “center” starts at both $y$ words, and “meet” constrains forward round one against inverse round two.

For sparse bases we apply randomized information-set permutations and retain low-weight independent row combinations with the correct transformed RHS. Trial 0 at 64 bits imports the original Way 2 certified weight-15–18 basis. Exhaustive enumeration of the entire row space at widths 12–28 certified that the weight multiset of our sampled basis matched a minimum-total-weight basis for both trials at every tested width. The exact check needs only one independent basis per weight bucket. All three observation encodings represent the same affine constraint. In an isolated exact Gaussian propagator, consistency and forced coordinates depend only on the restricted row space and RHS, so the three bases imply exactly the same bits. A solver can still change its ordering, learned clauses and propagation cost. [ISD and RHS generation](experiment.py) · [Toy certificates](basis_certificate.json) · [Certificate generator](light.cpp) · [Original 64-bit basis](../xsetseed_astra_way2/light_basis64.json)

Cells are **median conflicts / median wall seconds** across trials 0 and 1 when both completed. “1/2 complete” and “0/2 complete” are censored endpoints. A dash marks an unmeasured configuration. All decision and propagation counts are in the CSV. “Gaussian” explicitly enables online elimination, sets the minimum matrix size to two rows and disables automatic shutdown. At 64 bits the verbose run actually initialized the 4,295 by 8,257 forward matrix. A full-width augmented diagnostic initialized a 6,573 by 12,424 matrix. The no-GJ control logged zero selected matrices. [Native runner](cms.cpp) · [64-bit matrix log](verbose_64_0_rref_base.log) · [No-GJ control log](nogauss.log)

At width 18, adding the differential constraints multiplied median conflicts by **{rfc:.2f}** and median wall time by **{rft:.2f}** relative to matched Gaussian RREF runs. Auxiliary clauses changed branching and per-conflict costs. The relative performance of lighter rows varied across paired widths.

{ablation(enc,{'compare','scaling','ablate','cadical20','cadical_long','focus','interval'})}

{ablation(orient,{'orientation'})}

### Exact differential constraints

The augmented circuit introduces $D=v_H-v_L$, $Q=y_H-y_L=K_1D$, $R=w_H-w_L$, and $x_H-x_L=K_2R$. It imposes the cyclic interval $G-2(2^{{n-a}}-1)\\le D\\le G+2(2^{{n-a}}-1)$ using forbidden binary prefixes. For a shift with offset $o$ and translated offset $d$, let $c_o,c_d$ be the incoming carries of the two additions. Then $o\\oplus c_o$ is the branch XOR before the shift and $d\\oplus c_d=A_s(o\\oplus c_o)$ after it. Explicit parity equations couple adjacent lanes, and the two majority transitions compute their outgoing carries. Round one uses $(o,d)=(G,D)$ and round two uses $(Q,R)$. The second-interval variant also introduces $E=R-Q$ and explicitly restricts its cyclic distance from zero to $2(2^{{n-b}}-1)$. This factorization shares the actual branch variables.

The C++ external propagator visits columns $j,j+s,j+2s$ together. Its at-most-64 carry states track the input-addition and shifted-addition carries across the at-most-three lanes. Origin labels tie the carries at the far end to the next lane's initial carries. Forward/backward reachability keeps exactly the values supported in each of eight partially assigned words, including either offset. A second eliminator restricts the public observation rows to the currently unresolved coordinates. New literals and conflicts become clauses guarded by the current assumption prefix. CMS performs unrestricted CDCL and online elimination inside each residual cube. The interface operates at external branching nodes. Residual cubes use CMS’s internal decision policy. The direct IPASIR-UP implementation in the next subsection operates inside CDCL. The matched lookahead-only CMS control uses the same split rule and solver simplification settings. [Automaton](automaton.h) · [C++20 solver](native.cpp)

The automaton matched exhaustive feasibility and **all** forced coordinate values on 1,000 partial-assignment cases with fixed and variable offsets, including 156 impossible cases and 28,156 newly forced literals. The main dynamic suite produced **{num(aused)}** external carry units, **{num(count(allstat,'external_gauss_units'))}** extra observation units and **{num(count(allstat,'external_conflicts'))}** external conflicts across its recorded trials. Lookahead compares the product of the two branch-propagation counts over candidates from the seed low/high ends, middle $y_L$, carries, $x_H$ and $D$. It commits to six dynamic decisions before handing the leaf to native CDCL. [Exhaustive propagator check](check_automaton.cpp) · [Check result](automaton_check.json) · [Dynamic trials](dynamic.jsonl)

{ablation(dyn,{'dynamic','focus'})}

The longer paired 22-bit runs retain each trial individually.

{focus22}
{guided_text}
The fixed-order suite partitions on the first $\\min(8,n-8)$ selected bits and reuses one incremental solver across all cubes. The orders are low seed bits, high seed bits, middle-first $y_L$, carries of $u+G$, and low $x_H$ bits. These are explicit top-level decisions. CMS retains its normal internal branching policy below the cut.

{ablation(heur,{'branch'})}

### Propagation inside the CaDiCaL CDCL loop

I also implemented native C++ IPASIR-UP callbacks on CaDiCaL 1.9.5. The public dense XOR rows are removed from CNF and enforced by the external eliminator. Each derived XOR unit has an explicit explanation from the contributing original row combination. Each automaton unit or conflict has a clause justified by the current assignments in its round. CaDiCaL consumes these reasons during conflict analysis. A complete-model callback independently checks the public rows. The output-only control watches the public output variables. A second Gaussian-only control watches exactly the same interface variables as the carry runs, isolating the effect of invoking the automata. The other controls run carry propagation on every changed scope or once per sixteen scope changes.

The reversible implementation maintains an RREF basis as output assignments arrive. Removing an assigned pivot creates at most one row requiring a new pivot. Saved basis states permit exact rollback. The carry engine caches admissible arcs for each column and updates forward and backward origin labels from the range of changed columns. An independent brute-force test checked **1,500** random Gaussian restrictions and backtracks, including **680** inconsistent systems. The cached automaton passed the same 1,000 full-support checks as the original. [Internal callbacks](ipasir.cpp) · [Reversible propagation](incremental.h) · [Gaussian verification](gauss_check.json) · [CaDiCaL 1.9.5 interface](https://github.com/arminbiere/cadical/blob/rel-1.9.5/src/cadical.hpp)

{ablation(upnames,{'ipasir','incremental','reasons','up_long','observed'})}

{upstats}

A further reason-minimization variant attempts to drop four groups of antecedents from long explanations. Each successful deletion is certified by an exact carry infeasibility check under the reduced assignment. The raw records count deletion queries and removed literals. [Reason experiments](reasons.jsonl)

The callback columns count generated candidates, which can overlap with subsequent CNF propagation. The reason count records requests actually made by the solver. The raw incremental records include Gaussian push/rollback and column cache counters. [IPASIR-UP trials](ipasir.jsonl) · [Incremental trials](incremental.jsonl)

### Matched encoding exponents

These OLS fits use trial 0 and trial 1, unlike the primary 1-and-2 panel. Each row states every jointly completed width used. The fit excludes censored endpoints. Differences between unequal width sets are descriptive.

{table(['Solver and encoding','Paired completed widths','Conflict slope','Time slope'],[trend(label,pred) for label,pred in scopes])}

Independent uniform target controls include {sum(r['complete'] and not r['solutions'] for r in uniform)} complete zero-solution proofs. [Uniform-target measurements](uniform.jsonl)

{ur}

## The 64-bit obstruction measured on exact cubes

Each row below pools 512 random anchors for each of two matrix trials and three geometries. The free bits are the lowest $f$, the highest $f$, or $f$ uniformly selected positions. For each cube we enumerate every physical output, compute exactly which output bits vary, and compute the true affine hull dimension of the physical pairs and their syndromes. “Unknown rank 64” counts cubes where the columns of the varying output bits span all syndromes. “Syndrome hull 64” counts cubes whose actual syndromes affinely span all syndromes.

{table(['Free seed bits','Cubes','Mean varying output bits','Unknown rank 64','Physical hull dim.','Syndrome hull 64'],hull_table)}

For a fixed physical cube with affine dimension $h\\ge64$, an independent uniformly random full-row-rank matrix projects its affine hull surjectively with probability $\\prod_{{i=0}}^{{63}}(1-2^{{i-h}})/\\prod_{{i=0}}^{{63}}(1-2^{{i-128}})$. This follows by restricting a random linear map to a basis of the hull and conditioning on full row rank. The smallest measured seven-free-bit physical hull had dimension 122. For any such fixed cube, a union bound gives a random-matrix failure probability less than approximately $2^{{-58}}$. Within each 512-anchor matrix-and-geometry stratum, zero observed rank failures give a one-sided 95% binomial upper limit of 0.584% on the failure frequency under independent anchor sampling. The measured ranks explain the lack of pure GF(2) rejections on these seed cubes. Auxiliary-variable branching, nonlinear learned relations, non-coordinate partitions and worst-case matrices lie outside this measurement. [Packed rank experiment](hull.cpp) · [Rank histograms](hull.jsonl)

### Direct 64-bit root runs

All root rows below were CPU-capped. Matrix construction and search both occur at actual width 64. No extrapolation from eight-bit cubes is used here.

{table(['Trial','Engine / augmentation / rows','Conflicts','Decisions','Propagations','CPU s','Peak MiB'],rootrows)}

A second independent 64-bit Stern experiment built a rank-64 basis of weights 15–18 for trial 1 as well. Its 64 rows have weights 15 once, 16 four times, 17 forty times and 18 nineteen times. “sternhybrid” adds those to the RREF. [C++ Stern sampler](stern.cpp) · [Reproducible bases](stern64.json) · [Second-matrix runs](stern.jsonl)

{stern_table}

On the same two 64-bit cubes per matrix, one planted and one independent, the light-basis and RREF comparisons were as follows.

{widebasis()}

### Sampled cubes

The following rows use uniformly selected cube assignments, separately from the planted-cube records in the raw file. Values are medians of **observed** counts and times across these runs, including work to a cap. A completion median is unavailable when any underlying run was censored.

{table(['Word bits','Free bits','Completed','Wall s','Conflicts','Decisions','Propagations'],slice_rows)}

A partition into $2^{{64-f}}$ cubes allows only $2^{{f-9}}$ GPU-seed equivalents per cube under a $2^{{55}}$ budget, including preparation. That is **0.5** seed equivalents with eight free bits, **8** with twelve and **128** with sixteen. These static-cube runs use a freshly constructed solver for each cube. Shared incremental search can reuse learned clauses and amortize initialization. [8-bit slices](slices.jsonl) · [Larger slices](wide.jsonl)

## Hardware calibration and extrapolation

The supplied $465\\times10^9$ rate gives **{2**55/stated/3600:.2f} hours** for $2^{{55}}$ seed equivalents and **{2**64/stated/86400:.1f} days** for $2^{{64}}$. I also measured the complete folded predicate, including both 64-bit mixers and all dense checks, on the local RTX 5080. Across two matrices and three equivalent bases, the median of the six eight-row-prefilter rates was **{rate/1e9:.2f} billion seeds/s**. Each rate uses eight CUDA-event-timed $2^{{30}}$-seed runs after a warm-up. The kernels check eight rows unconditionally, then reject on the first failing remaining row. The $2^{{22}}$-seed check at each setting matched an independent CPU scan. Further kernel optimization could raise this measured rate. At that rate the $2^{{55}}$ time budget is **{2**55/rate/3600:.2f} hours**. [CUDA kernel](dense_gpu.cu) · [Timing samples](gpu.jsonl)

At width 20 the observed forward solver took **{lo20*1e6:.1f}–{hi20*1e6:.1f} µs per conflict**, or **{lo20*stated/1e6:.1f}–{hi20*stated/1e6:.1f} million** supplied-rate seed evaluations. The local full-predicate GPU rate gives **{lo20*rate/1e6:.1f}–{hi20*rate/1e6:.1f} million**. A single-core direct scalar scan at width 24 ran at a median **{cpu24/1e6:.1f} million seeds/s**. That CPU rate makes a conflict worth thousands of scalar checks and explains why the backend used for calibration matters. The ratios compare elapsed time on the stated devices.

Two longer 64-bit forward Gaussian root runs reached a median **{deepcost:,.0f} conflicts/s** over 40 CPU seconds per matrix. If that initial rate were sustained throughout the proof, the supplied-rate $2^{{55}}$ budget would allow **{cap64/1e6:.1f} million conflicts** in total. Anchoring at the measured {nmax}-bit conflict median would then require a conflict slope no higher than **{capalpha:.4f}** over the remaining bits. Solver throughput can change over a long proof. [40-second root measurements](deep64.jsonl)

Extending the observed paired wall-time slope from width {nmax} gives approximately **$2^{{{xt:.1f}}}$ supplied-rate seed equivalents** at width 64. This is a conditional extrapolation over {64-nmax} bits. Even holding the earlier one-round wall slope fixed at 0.77470 from the measured two-round anchor gives **$2^{{{math.log2(stated*anchor)+.77470*(64-nmax):.1f}}}$**. The target would need a qualitative change in scaling, a large constant-factor improvement, or both. Across the measured jobs, the peak solver-process RSS in the recorded grid was **{max(r['rss_kib'] for r in data)/1024:.1f} MiB**. A general hardness bound remains open.

## Control using exact word evaluations at the leaves

The carry-guided split branches whenever the unknown seed bit determines the next carry. A fixed carry advances without a branch. Remaining required splits use free seed bits. The residual scan exhausts each empty cube and stops at the first match in each nonempty cube. The positive-cover encoding uses a selector per surviving cube and lets the unmodified CDCL solver enumerate its solutions to UNSAT. Each run is exact, but the rejection certificate explicitly pays for the word evaluations. At 28 bits every completed positive-cover run evaluated at least **{100*frac:.5f}%** of all seeds before counting the remaining CDCL work.

{table(['Bits','Backend','Free bits','Word evaluations, min–max','Median conflicts','Median decisions','Median props','Median scan + solve s'],cover_rows)}

[Carry-guided leaf enumerator](wordcut.cpp) · [Compressed positive-cover runs](cover.jsonl) · [Negative-cube clause control](wordcut.jsonl)

## Reproduction

Run `bash build.sh` from this directory. `python3 experiment.py 16 0 --backend gauss --extra carry` executes one enumeration with native XOR and differential constraints. `python3 experiment.py 16 0 --backend native --extra carry --depth 6` enables the external propagator. `python3 batch.py compare 2` runs the matched reduced-width comparisons using the existing Python 3.12 PySAT wheel. The batch driver skips existing records with the same full job specification, including a recorded cap. `python3 report.py` rebuilds the CSV and this report. The optional plot uses Matplotlib. Run `bash build.sh gpu` to compile the CUDA benchmark. Dependency headers, the CMS shared object and the original 64-bit light basis are read from sibling Way 1 and Way 2 directories. [Batch driver](batch.py) · [Build commands](build.sh) · [Plot source](plot.py)
"""
def absolute_link(match):
    target=match.group(1)
    if target.startswith(('https://','http://','#','/')):return match.group(0)
    return ']('+str((ROOT/target).resolve())+')'
(ROOT/'REPORT.md').write_text(re.sub(r'\]\(([^)]+)\)',absolute_link,doc))
print(len(data),'observations;',len(panel),'paired widths;',nmax,'widest')
