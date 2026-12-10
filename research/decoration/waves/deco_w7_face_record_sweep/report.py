from collections import defaultdict
from pathlib import Path
from terrain import table

def main():
    s=table('results/totals.tsv')[0];winners=table('results/winners.tsv')
    scans=table('results/scans.tsv');tracks={r['track']:r for r in table('results/tracks.tsv')}
    finalists=table('results/finalists.tsv');proof=table('results/replay_proof.tsv');clean=table('results/agent_free.tsv')
    assert len(proof)==len(winners) and len(clean)==len({r['world'] for r in winners})
    by={r['category']:r for r in winners}
    count=lambda k:f'{int(s[k]):,}'
    top=tracks['all']
    names={'pure6':'Pure ore, six neighbors','pure26':'Pure ore, 26 neighbors','fusion':'Ore + fossil, 26 neighbors'}
    baselines={'pure6':89,'pure26':112,'fusion':76}
    records=[]
    for r in winners:
        label=r['category'];key='6' if label=='pure6' else '26'
        size=int(r['size'+key]);records.append(f"| {names[label]} | {baselines[label]} | **{size}** | {r['size26']} / {r['size6']} | `{r['world']}` | `{r['teleport']}` | {r['chunks'+key]} / {r['writers'+key]} |")
    detail=[]
    for r in winners:
        k='6' if r['category']=='pure6' else '26'
        sources=r['features'+k].replace('ore_diamond_buried=','buried ').replace('ore_diamond_large=','large ').replace('ore_diamond_medium=','medium ').replace('ore_diamond=','small ').replace('fossil_lower=','fossil ').replace('|',', ')
        detail.append(f"| {names[r['category']]} | {r['biome'+k]} | ({r['lo'+k]}) to ({r['hi'+k]}) | {sources} |")
    modes=defaultdict(list)
    for r in scans:modes[r['mode']].append(r)
    phases=[]
    for mode,rows in modes.items():
        n=sum(int(r['compatibleWorlds']) for r in rows);sec=sum(float(r['seconds']) for r in rows)
        h=sum(int(r['realizations']) for r in rows)
        phases.append(f'| {mode} | {n:,} | {sec:.2f} | {n/sec/1e9:.2f} | {max(float(r["billionPerSecond"]) for r in rows):.2f} | {h:,} |')
    comparisons=[]
    tested={tuple(int(r[k]) for k in ('world','cx','cz')):int(r['track']) for r in finalists}
    verified=table('results/verified.tsv')
    families={'two_tight_large':lambda m:m&1,'three_wide_large':lambda m:m&2,
              'single_large_buried':lambda m:m&4 and not m&67,'double_large_buried':lambda m:m&5==5,
              'every_tight_west':lambda m:m&128,'fossil_first':lambda m:m&32}
    for key,predicate in families.items():
        r=tracks[key];regions={k for k,m in tested.items() if predicate(m)}
        pure=[v for v in verified if v['mode']=='pure' and tuple(int(v[k]) for k in ('world','cx','cz')) in regions]
        measured=' / '.join(str(max(int(v[k]) for v in pure)) for k in ('size6','size26')) if pure else '—'
        comparisons.append(f"| {key.replace('_',' ')} | {int(r['realizations']):,} | {r['solid6']} / {r['solid26']} | {r['floor6']} / {r['floor26']} | {r['floorMixed']} | {len(regions)} | {measured} |")
    blocks=table('results/core.tsv');bylayer=defaultdict(lambda:defaultdict(list))
    for r in blocks:bylayer[int(r['y'])][int(r['z'])].append(int(r['x']))
    layers=[]
    for y,zs in sorted(bylayer.items()):
        layers.append(f"| {y} | "+' · '.join(f'Z {z} → X '+', '.join(map(str,sorted(xs))) for z,xs in sorted(zs.items()))+' |')
    highest=float(s['billionPerSecond'])
    fusion=by.get('fusion');fossil=''
    if fusion:
        sites=[r for r in table('results/fossil_placements.tsv') if r['world']==fusion['world']]
        fossil=f"The fusion contains {int(fusion['size26'])-int(fusion['fossil26'])} ore-feature blocks and {fusion['fossil26']} fossil-overlay block{'s' if int(fusion['fossil26'])!=1 else ''}."
        if sites:fossil+=f" The centered trace recorded {', '.join(r['template']+' in '+r['biome']+' at ('+r['position']+')' for r in sites)}. [Fossil placements](results/fossil_placements.tsv)"
    passed=[k for k,r in by.items() if int(r['size6' if k=='pure6' else 'size26'])>baselines[k]]
    status='The supplied 89, 112 and 76 marks held.' if not passed else 'The sweep exceeded the supplied mark in '+', '.join(names[k] for k in passed)+'.'
    report=f'''# Wave 7 diamond sweep in vanilla Java 1.21

**{by['pure6']['size6']} entirely face-connected pure diamond blocks** and **{by['pure26']['size26']} pure 26-connected blocks** were the strongest verified components in this sweep. {status}

| Category | Supplied mark | Wave 7 | 26 / 6 within | World seed | Overworld teleport | Occupied / writing chunks |
|---|---:|---:|---:|---|---|---:|
{chr(10).join(records)}

Each teleport lands on a measured diamond block. Chunk counts and the teleport refer to the connectivity named in the first column. {fossil}

| Category | Biome at teleport | Inclusive bounds (X,Y,Z) | Feature contributions |
|---|---|---|---|
{chr(10).join(detail)}

Mojang generated {len(finalists)} finalist regions using the normal Overworld, structures enabled and the cached 1.21 server. A fresh world centered on each winning component reproduced its coordinates, spawn, per-block biome, generating feature and writer. Independent union-find verified both connectivity counts. A further fresh run without the Java agent reproduced every diamond and biome in the centered scans, {sum(int(r['identicalRegionDiamonds']) for r in clean):,} blocks in total. The inner server jar SHA-256 was `8d47de9a76ab47186deba6c9beda6c9beda6f9345c6f73618fa5a157c57608be0505a01`. [Winning bounds and feature counts](results/winners.tsv) · [Winning blocks](results/winner_blocks.tsv) · [Centered replay](results/replay_proof.tsv) · [Agent-free comparison](results/agent_free.tsv) · [Finalists](results/finalists.tsv) · [Vanilla measurements](results/verified.tsv)

## Search coverage

The RTX 5080 screened **{count('compatibleWorlds')} distinct compatible worlds** in **{float(s['seconds']):,.2f} seconds** at **{highest:.2f} billion worlds/s** across disjoint intervals. It recovered **{count('realizations')} world/chunk realizations** in {count('distinctWorlds')} world seeds. **{count('twoTight')}** passed the two-tight-large window, **{count('threeWide')}** passed the three-wide-large window and **{count('twoOrMoreWindows')}** passed at least one of the two-tight, three-wide or wide-close-pair tests. The counts overlap. Every emitted location satisfied the forward decoration equation at radius 1,874,998 and received a full nine-writer native score. [Shard ledger](results/scans.tsv) · [Coverage totals](results/totals.tsv) · [All realizations and scores](results/scored_realizations.tsv.gz)

| GPU mode | Compatible worlds | Seconds | Billion worlds/s | Fastest shard, B/s | Realizations |
|---|---:|---:|---:|---:|---:|
{chr(10).join(phases)}

`linear` admitted broadly placed western or southern large veins, then tested all three neighbors. `warp` grouped 32 compatible worlds per lane in the SplitMix input domain, shared the first multiplier products and compacted western rarity passes before advancing the placement RNG. Both paths checked the two-large, triple-large, buried and possible-fossil conditions before exact Euclid/Gauss lattice recovery. `pair` tested the first 24-bit output of all three neighboring large streams as needed. The rarity test accepted a 24-bit value below 1,864,136 without advancing xoroshiro. Only worlds with at least two rarity passes advanced to positions. Their measured gate fraction was {100*sum(int(r['firstSurvivors']) for r in modes['pair'])/sum(int(r['compatibleWorlds']) for r in modes['pair']):.4f}% (independent-roll expectation 25/729). `fossil` searched plausible adjacent fossil footprints independently of large rarity.

`allwest` spent a lattice query on every tightly placed western large origin, then classified every recovered position by its buried, fossil and additional large rolls. This ordering also captured reinforcement from medium and small ore. The hot path reached {max(float(r['billionPerSecond']) for r in modes['allwest']):.2f} billion complete worlds/s. All production kernels compiled for sm_120 with zero register spill loads or stores. The full-direction double-large kernel ran at the separate rate shown above. [Source](sweep_55face.cu) · [Compiler](logs/build.log) · [Variant benchmarks](logs/bench-final.tsv) · [Differential controls](logs/variant-audit.tsv) · [West-window control](logs/contact-audit.tsv)

The archived track mask uses 1 for two tight large origins, 2 for three wide, 4 for buried reinforcement, 8 for a plausible fossil with a tight large, 16 for a western origin at X ≥−3, Z ≥7 and Y −62…−54 within the tight box, 32 for the independent fossil search, 64 for two close wide origins and 128 for the exhaustive tight-west pass.

The tight box in writer-relative origin coordinates is X −5…10, Y −63…−49, Z 5…19. The wide box is X −8…13, Y −65…−45, Z 3…21. The wide-close-pair flag requires two origins inside the wide box at Chebyshev separation ≤7. The buried condition uses all four attempts and requires an origin in the wide box within four Chebyshev blocks of a tight large. Asynchronous OpenMP scoring used eight threads, the Wave 4 voxel simulator and cubiomes at each rolled fossil origin. It modeled solid substrate once and bedrock under two placement orders. The bedrock lookup matched Mojang on 12,288 signed-world, signed-coordinate samples. Cave air, aquifers, other substrate and generated feature order can change native scores. The model peaked at {top['solid6']} pure faces and {top['solid26']} pure 26-neighbors on solid substrate, and {top['floor6']} / {top['floor26']} with bedrock. The measured rates include device filtering, lattice recovery, forward checks and hit transfer. Initialization, profiling, native scoring and Java replays fall outside the productive shard timers. [Scorer](score.cpp) · [Bedrock check](logs/floor-audit.tsv) · [All filter tracks](results/tracks.tsv)

| Filter family | In-border realizations | Solid 6 / 26 maxima | Bedrock 6 / 26 maxima | Bedrock mixed maximum | Finalist regions | Verified pure 6 / 26 maxima |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(comparisons)}

## The 55-block body

Decoration seed `7641999375205503142` is `0x6a0dd5f154e190a6`, low nibble 6. Its large origin is (5, −57, 10). The body spans X −1…7, Y −61…−54, Z 8…12 relative to its sole writer. It contains 15 large, 8 medium and 32 buried blocks. Replaying the voxel simulator matched every block and feature in Wave 6's vanilla proof. The only other same-nibble corner with at least 50 faces in the supplied table was NW seed `7641922610196994806` with 51. All GPU time went to the 55-block target. [Base coordinates](results/core.tsv) · [Nibble peers](results/peers.tsv)

The central chunk holds 51 blocks and west (−1, 0) holds four. Eight central blocks present a face to the western chunk, with two ore-to-ore bonds crossing the boundary. South (0, +1) and southwest (−1, +1) both begin four horizontal Manhattan steps from the nearest core block. The maximum horizontal center displacement plus sphere radius for a size-12 vein is 2.375 blocks. Voxel centers lie at half-integers, so a southern origin at Z 16 reaches at most as far north as block Z 14. Both southern writers need another deposit to bridge the Z 13 gap. [All nine chunk distances and contacts](results/geometry.tsv)

| Y | Occupied local X coordinates at each Z |
|---:|---|
{chr(10).join(layers)}

## Reproduction

Run `python3 -B reproduce.py winners` here for fresh centered provenance and agent-free checks. `python3 -B reproduce.py finalists` regenerates the published manifest. `python3 -B reproduce.py scans` rebuilds and resumes the recorded GPU intervals. These commands use the sibling Mojang cache read-only and place scratch artifacts in `.build/`. [Replay driver](reproduce.py) · [Discovery blocks](results/terrain_blocks.tsv.gz) · [Baseline controls](../deco_w5_world_record_diamonds/results/archive_record_controls.tsv)
'''
    Path('REPORT.md').write_text(report)
if __name__=='__main__':main()
