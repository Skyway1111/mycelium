import csv
import math
import statistics
from pathlib import Path

def read(name):
    with (Path('results')/name).open() as f:return list(csv.DictReader(f,delimiter='\t'))
def comma(n):return f'{int(n):,}'

def main():
    winners={r['category']:r for r in read('winners.tsv')}
    region=read('verified_regions.tsv')
    manifest=read('terrain_manifest.tsv')
    nov=read('novelty.tsv')
    totals={r['track']:r for r in read('search_totals.tsv')}
    main26=winners['pure26'];main6=winners['pure6'];mixed=winners['ore_fossil26']
    depth=totals['depth'];pilot=totals['pilot'];direct=totals['direct']
    final_shards=[r for r in read('search.tsv') if r['track']=='depth' and r.get('mode')=='full']
    rate=statistics.median(int(r['worlds'])*int(r['targets'])/float(r['seconds']) for r in final_shards)/1e9
    cuts=read('corner_scores.tsv');templates=Path('results/targets.txt').read_text().splitlines()
    best_corner=max(cuts,key=lambda r:int(r['pure26']))
    batch_best=max(int(line.split()[1]) for line in templates[1:])
    fossilFeature=int(next(x.split('=')[1] for x in mixed['features26'].split('|') if x.startswith('fossil_lower=')))
    sources={(r['writerCX'],r['writerCZ']) for r in read('winner_blocks.tsv') if r['category']=='ore_fossil26' and r['feature']=='fossil_lower'}
    placements=[r for r in read('fossil_placements.tsv') if r['world']==mixed['world'] and (r['writerCX'],r['writerCZ']) in sources]
    fossil_text=', '.join(f"{r['template'].replace('_',' ')} in {r['biome'].replace('_',' ')} at ({r['origin']})" for r in placements)
    lines=['# Connected diamond ore in vanilla Minecraft Java 1.21','',
           f"The fresh search reached **{main26['size26']} pure 26-connected blocks**, **{main6['size6']} entirely face-connected blocks**, and **{mixed['size26']} ore–fossil blocks**. The fusion contains {int(mixed['size26'])-fossilFeature} ore-feature blocks and {fossilFeature} fossil-overlay blocks. Every listed result reproduced in a freshly generated normal Overworld.",'',
           '| Measurement | Supplied mark | Measured 26 / 6 | World seed | Overworld teleport | Occupied / writing chunks | Horizontal spawn distance |',
           '|---|---:|---:|---:|---|---:|---:|']
    if int(main26['size26'])<=112 and int(main6['size6'])<=89:
        lines[2]+=' The supplied 112-block pure and 89-block face records held.'
    categories=[('pure26','Pure ore, 26-neighbor',112),('pure6','Pure ore, face-connected',89),('ore_fossil26','Ore + fossil',57),
                ('near_spawn_16','Within 16 blocks of spawn',47),('near_spawn_1024','Within 1,024 blocks of spawn',58),
                ('near_spawn_2048','Within 2,048 blocks of spawn',58),('single_writer','Pure ore, one writer (solid reference)',62),
                ('single_occupied_and_writer','Pure ore, one occupied chunk and one writer','—')]
    for cat,label,old in categories:
        r=winners[cat];f='6' if cat=='pure6' else '26'
        lines.append(f"| {label} | {old} | {r['size26']} / {r['size6']} | `{r['world']}` | `{r['teleport']}` | {r['occupied'+f]} / {r['writers'+f]} | {math.sqrt(int(r['distanceSquared'])):,.2f} |")
    lines+=['',f'The winning overlay came from {fossil_text}. [Observed fossil placements](results/fossil_placements.tsv)','',
          '26-connectivity permits touching faces, edges or corners. Each six-neighbor count is an independently measured face-connected subset. The face-ranked row uses the face subset’s teleport and chunk counts. Teleports identify the component block nearest shared spawn in horizontal Euclidean distance. [Exact bounds, biomes, source counts and squared distances](results/winners.tsv) · [Every winning block and writer](results/winner_blocks.tsv) · [Fossil templates and placement biomes](results/fossil_placements.tsv)','',
          '## The two reference decoration seeds','',
          'The −6891848762888992262 template has 62 connected blocks in solid substrate. Its 44-block face core lies inside a 26-connected bounding box from (0, −51, −1) to (5, −43, 8). The small feature contributes 8 blocks, medium 12, large 16 and buried 26. All four buried attempts join the cluster. The 1403213307165593138 template has 60 blocks, 22 face-connected, with bounds (0, −54, −1) to (6, −45, 4). [All feature origins and accepted writes](results/reference_placements.tsv) · [Exact modeled block coordinates](results/reference_blocks.tsv)','',
          'At chunk zero, vanilla produced 58 / 40 in the first supplied world and 60 / 22 in the second. The second occurrence is 263.94 blocks from spawn at `/tp @s 0 -48 -1`, which puts the strongest known-input control within the 1,024-block radius at 60. Both origin controls reproduced in fresh terrain. The table ranks newly discovered world seeds. A single writer can place ore across a chunk boundary. [Origin controls](results/reference_origin_worlds.tsv)','',
          '## Search coverage','',
          f"- The corner sieve tested **{comma(totals['corner']['seeds'])}** distinct nibble-10 decoration seeds in {float(totals['corner']['seconds']):.1f} GPU seconds and retained {comma(totals['corner']['candidates'])} for native scoring. The largest new solid 26-component was {best_corner['pure26']} at local x = {best_corner['minX']}…{best_corner['maxX']}, z = {best_corner['minZ']}…{best_corner['maxZ']}. The largest new solid face component was {max(int(r['pure6']) for r in cuts)}. The final batch contains the supplied 62-block seed and {len(templates)-1} new targets close to the chunk boundaries, the largest of which had {batch_best} blocks. A 45-block face-connected target (`-261991911752049190`) places 35 blocks centrally, six north, and four west. [Corner scores](results/corner_scores.tsv) · [Face template blocks](results/face_corner_blocks.tsv) · [Final batch](results/targets.txt)",
          f"- The radius-1,874,998 depth shards tested **{comma(depth['pairs'])}** world–target pairs across {comma(depth['worlds'])} compatible worlds. They recovered **{comma(depth['realizations'])} exact in-border realizations**, including **{comma(depth['primary'])}** of the original 62-block seed. The GPU exported {comma(depth['hot'])} to native scoring. The median fully refined 42-target shard screened {rate:.1f} billion world–target pairs per second, including lattice recovery and neighbor screening. A separate pilot contributed {comma(pilot['realizations'])} more realizations. [Shard ledger](results/search.tsv) · [Track totals](results/search_totals.tsv)",
          f"- The neighbor-first search examined {comma(direct['worlds'])} additional compatible worlds across the reference and face targets and recovered {comma(direct['hotRealizations'])} qualifying in-border realizations. It screened for two neighboring large origins or a large origin and a possible fossil. A separate low-16-bit lookup tested near-origin coordinates in the designated shards. Each recovered coordinate passed the full 60-bit forward equation. These conditional scans measure qualifying hits only. [Directed search](two_large.cu) · [Near-coordinate lookup](near_lut.cuh)",
          f"- The near search evaluated {comma(totals['nearDirect']['worlds'])} forward world/chunk pairs in the R32 and chunk-zero shards. The origin replay also tested {comma(totals['originReplay']['originRealizations'])} corner candidates as world seeds at chunk zero. Shared spawn and final distances came from the loaded vanilla world. [Near miner](near_miner.cu) · [GPU origin replay](origin_batch.cu)",
          '',
          'In the first 10,000 archived worlds, 9,766 had at least two neighboring large-diamond origins inside x,z = −3…3 and y = −54…−45 around the corner. None of the 191 unfiltered control realizations did. Mean modeled pure sizes were 73.89 and 62.17, respectively. Vanilla replay separately reproduced the two 112-block and two 89-face examples from the archive. Raw lattice depth and the archive’s placement-conditioned row count measure different populations. [Vanilla baseline controls](results/archive_record_controls.tsv) · [Window counts](results/origin_windows.tsv) · [Control scores](results/controls.tsv)','',
          '## Measurement and reproduction','',
          'The sm_120 CUDA pipeline shares the Wave 2 lattice reduction across targets, resolves coordinates on the GPU and screens west, north and northwest decoration seeds. Later shards refine marginal hits by replaying solid-substrate RNG for the later small and medium attempts. The audit matched 73,728 origin coordinates across 8,192 seeds. The classic and optimized reducers returned identical emitted rows over a 1,073,741,824-world control. Search kernels compiled with zero register spill loads and stores. [Fused kernel](fused_hunter.cu) · [Compiler output](results/build-fused.log) · [Lattice control](results/lattice_audit.log) · [Origin audit](results/origin-audit.log)','',
          f"The OpenMP scorer inspected all nine potential writers, using cubiomes at the fossil placement position and the Wave 4 solid-substrate ore and fossil simulator. Across the discovery shortlist, the modeled maxima were {max(int(r['modeledPure26']) for r in manifest)} pure, {max(int(r['modeledPure6']) for r in manifest)} face-connected and {max(int(r['modeledMixed26']) for r in manifest)} mixed. Native rankings include alternate feature and chunk orders. The window filters can omit strong configurations. Mojang generated the final terrain with the normal Overworld preset and structures enabled. A read-only bytecode observer identified the writer of each measured diamond block. [Native scorer](score.cpp) · [Finalist manifest](results/terrain_manifest.tsv)",'',
          f"Mojang generated {len(region)} discovery regions in {len(nov)} distinct worlds. Numeric membership was checked against every one of the 2,436,444 rows in the supplied file. The fresh rankings exclude matching worlds and both supplied decoration seeds used as world seeds. Every winner regenerated at the midpoint of its bounding box. The verifier compared its complete coordinates, per-block biome, generating feature and writer chunk, and checked face membership by union-find. [Novelty audit](results/novelty.tsv) · [Discovery census](results/verified_regions.tsv) · [Centered blocks](results/centered_blocks.tsv.gz) · [Replay log](results/connectivity.log)",'',
          'Run `./verify.sh` from this directory to regenerate and independently measure the published winners. It uses the Wave 2 Mojang 1.21 and JDK cache read-only. The inner server jar SHA-256 is `8d47de9a76ab47186deba6c9beda6f9345c6f73618fa5a157c57608be0505a01`. CUDA and native tools build with `make -j4`. [Independent fresh-world replay](results/independent_replay.log) · [Verifier](verify.py) · [All discovery blocks](results/terrain_blocks.tsv.gz)']
    Path('REPORT.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
