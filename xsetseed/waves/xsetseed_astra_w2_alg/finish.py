import html, json, math, statistics
from pathlib import Path
from summarize import *
timing,events,slopes,z3,_=metrics();algebra,cubes=alg()
h=json.loads((DATA/'classes_64_5_plus.json').read_text())['histogram']
counts=[]
for eta in range(5):
    C=sum(count*min(s,1<<eta) for s,count in enumerate(h))
    counts.append([eta,64-eta,f'{C:,}',f'{math.log2(C):.5f}',f'{math.log2(C)-eta:.5f}'])
ct=table(['Nullity','Rank of high block','Worst-case full checks','log₂ worst','log₂ expected upper bound'],counts)
doc=(R/'report.in').read_text()
for k,v in {'TIMING':timing,'SLOPES':slopes,'ALGEBRA':algebra,'SLICES':cubes,'COUNTS':ct,'ROOT':str(R)}.items():
    doc=doc.replace(k,v)
(R/'REPORT.md').write_text(doc)
(R/'MEASUREMENTS.md').write_text(f'''# Exact native solver event counts

Each CP-SAT cell gives branches / conflicts. HiGHS cells give the sum of branch-and-bound nodes across seed-blocking solves. Counts marked † come from a censored run. For fits we used complete widths only. For a censored initial run, the table uses a longer rerun when available. Solver versions and full-precision times are recorded in the raw files. [Data]({DATA})

{events}

The 8-bit HiGHS two- and one-round runs used 1,139 and 1,440 nodes respectively.

## Complete-enumeration fits

{slopes}

## Z3 first-check events

Statistics on the first check cover the search for one model. The subsequent incremental checks can reset the counter scope. All per-check dictionaries are preserved in the raw results.

{z3}

## Word-SMT replication through 16 bits

Cells give median complete seconds over trials 0, 1 and 2. These values are separate from the matched trial-zero tables. [Instances and results]({DATA})

'''+table(['Bits','Bitwuzla two','Bitwuzla one','Z3 two','Z3 one'],[[n,*[f"{statistics.median(json.loads((DATA/f'{e}_{n}_{s}_{r}.json').read_text())['wall'] for s in range(3)):.4f}" for e in ['bitwuzla','z3'] for r in [2,1]]] for n in [10,12,14,16]])+'\n')
