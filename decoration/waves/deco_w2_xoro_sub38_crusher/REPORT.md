# Xoroshiro128++ inversion on CPU

**Two consecutive raw outputs were exhaustively inverted in 156.14 seconds on eight CPU workers.** The compiled search visited exactly **62,733,861,853 nodes** (log₂ 35.8685), recovered two states, and reproduced both target words from each. A separate adaptive solver averaged **2^30.840 visited nodes** across 64 held-out native pairs. For the odd-packed decoration coefficients, a **58-bit fixed guess set** reduces the Wave 1 width by seven bits, and adaptive inversion averaged **2^48.667 nodes** on a fresh 64-pair evaluation.

## Two full outputs

| Search | Cost | Evidence |
|---|---:|---|
| PseudoGravity CUDA | 2^40 leaves | Fixed transcript count, equivalent full binary tree has 2^41 − 1 nodes |
| Wave 1 reordered propagation | 2^38.530 nodes | Published estimate, eight planted pairs |
| Wave 2 compiled bit-sliced search | 2^35.885 nodes | Arithmetic mean, 95% interval 35.839–35.930 in log₂ units |
| Wave 2 adaptive affine propagation | 2^30.840 nodes | Arithmetic mean, 95% interval 30.681–31.000 in log₂ units |
| Same adaptive search, counting every candidate-child propagation | 2^33.408 calls | 95% interval 33.267–33.545 |

The adaptive tree uses about 207 times fewer visited nodes than Wave 1. Its ten-candidate lookahead costs about 5.9 child propagation calls per visited node. The compiled solver uses a fixed decision order and generated SIMD operations. It is the faster implementation on this CPU. The reference CUDA count is a leaf count. GPU timing was outside this experiment. [Wave 1 comparison](/home/Matthew/claude-code/mycelium/decoration/waves/deco_w1_xoro_bridge/REPORT.md) · [CUDA reference](/home/Matthew/claude-code/mycelium/decoration/ref/from2nextlongs.cu)

| Full-run target and solutions | First word | Second word |
|---|---|---|
| Observed raw outputs | `d8e2ccd2b51b1139` | `5fe7c3ca0e577218` |
| Planted initial state, lo and hi | `c936bbf7b4ee3280` | `a625cbde537f4d96` |
| Second initial state, lo and hi | `f2bb1e7ff692b4cf` | `3b7a5493e096aa75` |

The full run processed 401.8 million logical nodes/s in aggregate on a Ryzen 7 7800X3D, GCC 16.2.1, with eight concurrent single-threaded C++ processes. Its 1,024 disjoint prefixes cover the entire tree. Counts for shared prefix levels were deduplicated exactly. The native target was selected by seed 804223 before measuring it. With the 56 original-state bits common to the two recovered states supplied independently, the adaptive solver recovered precisely the same two states in 13 nodes. [Exact counts by depth and wall clock](/home/Matthew/claude-code/mycelium/decoration/waves/deco_w2_xoro_sub38_crusher/results/exact-full.txt) · [Independent replay](/home/Matthew/claude-code/mycelium/decoration/waves/deco_w2_xoro_sub38_crusher/results/verification.txt)

## Four truncated outputs

The signed low half of Java's packed long can borrow from the high half. For an odd coefficient $v$, recover the first upper half as $((v \gg 32) + v_{31}) \bmod 2^{32}$. The second upper half is the low 32 bits with bit zero undisclosed. The four observed raw intervals therefore begin at **32, 33, 32, 33**, giving 126 observed bits. Both implementations accept the actual odd unsigned words as input.

| Packed-coefficient search | Result |
|---|---:|
| Wave 1 fixed guess width | 65 bits |
| Wave 2 fixed guess width | **58 bits**, at most 2^58 transcripts |
| Compiled search, 65-coordinate order | 2^57.477 visited nodes, 95% interval 57.400–57.552 |
| Adaptive search, original Wave 2 order | 2^48.803 visited nodes, 95% interval 48.590–49.012 |
| Adaptive search, trained order | **2^48.667 visited nodes**, 95% interval 48.208–49.145 |

The trained policy also used an estimated **2^51.801** candidate-child propagation calls (95% interval 51.442–52.182). Its 64 final output pairs used fresh seeds 2089417 and 3905123. Training used seed 73829 and a separate 12-pair policy comparison used seed 833741. The two packed policies have overlapping uncertainty intervals.

A repair search started from the 65-coordinate window, reached 61 through exchanges, then reached 58 by removing groups of coordinates and repairing the rank deficit. The 58-coordinate certificate deterministically recovers all state and carry bits for any valid transcript. It passed 256 fresh native transcript checks. The faster branching orders optimize different quantities and use additional coordinates. The sub-50 result is a mean tree-size estimate. A 55-bit fixed certificate, a sub-45 mean tree, and a full unrestricted packed CPU enumeration remain open here. [Static certificate](/home/Matthew/claude-code/mycelium/decoration/waves/deco_w2_xoro_sub38_crusher/packed-static.set) · [Bit masks](/home/Matthew/claude-code/mycelium/decoration/waves/deco_w2_xoro_sub38_crusher/packed-static.set.coords)

## How the search works

For each full adder with inputs $a,b,c$ and carry out $d$, set $u=a\oplus c$, $v=b\oplus c$, and $w=d\oplus c$. The exact nonlinear identity is $w=u\land v$. Every wire, including these three coordinates, is linear over the initial 128 state bits and the two carry vectors per step. The observed output bits impose linear equations. Two full words leave 256 affine dimensions. The two odd coefficients leave 514.

The fixed-set certificate repeatedly applies two rules. Gaussian elimination evaluates any row in the known span. If $u,v$ are known, the AND determines $w$. Saturation reaches full rank for the original 40 raw-word guesses and the new 58 packed guesses. Induction gives at most one initial state per fixed transcript. Exact native output verification discards inconsistent reconstructions.

The search considered all 640 named full-word wires and the three input parity coordinates of every AND. The 41-coordinate compiled order contains 19 unnamed parity coordinates and keeps only two of the original CUDA guesses. Width search tried random exchanges, greedy rank repair, fixed-width tabu search, conditional splits on already-known selectors, and joint truth tables for connected pairs and triples of gates. The best certified fixed width for full words is still **40**. These searches establish no lower bound of 40. [Circuit and coordinates](/home/Matthew/claude-code/mycelium/decoration/waves/deco_w2_xoro_sub38_crusher/circuit.py) · [Schedule search](/home/Matthew/claude-code/mycelium/decoration/waves/deco_w2_xoro_sub38_crusher/search.cpp) · [Joint projection](/home/Matthew/claude-code/mycelium/decoration/waves/deco_w2_xoro_sub38_crusher/joint.py)

The compiled solver projects the four permitted points of each AND onto the affine parities known at a prefix. A missing projected assignment rejects that prefix. Gates sharing an unresolved parity can impose incompatible values on it. The full-word generator also unrolls three rounds of implication propagation between gate parities. It emits native XOR, AND, OR, and mask checks for each level, issuing inexpensive checks before computing operands for deeper levels. SIMD lanes represent distinct search paths. The counters record logical binary nodes, including children that immediately fail. Python runs during code generation and shard orchestration. The search itself is C++20. [CPU solver](/home/Matthew/claude-code/mycelium/decoration/waves/deco_w2_xoro_sub38_crusher/xoro2_solver.cpp) · [Straight-line code generator](/home/Matthew/claude-code/mycelium/decoration/waves/deco_w2_xoro_sub38_crusher/compile.py)

The adaptive solver tracks each gate's admissible subset of $\{000,100,010,111\}$, with triples written in $u,v,w$ order. Whenever a parity has one value on that subset, it adds that affine equation and eliminates again. For example, learning $u=1$ immediately gives $w=v$ even when both bits are individually unknown. At each decision it probes both values of up to ten unresolved coordinates, favors conflicts and additional independent deductions, and keeps the chosen children's propagated states. Scoring only changes the order in which disjoint cases are explored. Empty gate domains reject impossible branches. Native output checks enforce soundness at leaves. [Adaptive solver](/home/Matthew/claude-code/mycelium/decoration/waves/deco_w2_xoro_sub38_crusher/conditional.cpp)

## Measurement and verification

| Single-worker compiled measurement | Two full words | Odd-packed coefficients |
|---|---:|---:|
| Exact sampled logical nodes | 743,958,285 | 373,929,144 |
| Measured wall time | 11.065478 s | 6.911236 s |
| Million logical nodes/s, 95% interval | 67.23 (66.68–67.79) | 54.10 (52.86–55.41) |
| Projected complete search, 95% interval | 15.74 (15.29–16.18) min | 117.58 (110.79–124.44) years |

On 16 planted full-word suffix subtrees, the adaptive C++ solver visited exactly 10,542 nodes in 1.0825 seconds, or 9,739 nodes/s. Applying that restricted-subtree rate to the full adaptive node estimate projects roughly 55 hours on one core. The mix of propagation costs can change across the tree. The complete eight-worker wall time above is a direct measurement for the straight-line solver.

The adaptive full and original packed estimates each use 64 fresh planted native states, split between seeds 621941 and 519827, with a cap of 192 live particles per output. Each surviving particle branches exactly as the DFS does. If a level has $m>C$ surviving children, retain a uniform subset of $C$ without replacement and multiply its weight by $m/C$. The estimate adds two nodes per weighted binary split and one root. This preserves the expected contribution of every node, including failed children. Probe counts use the same weights. Three sets of restricted-tree audits compare exhaustive counts against 32 independent low-particle estimates per tree.

For the compiled estimates, choose a uniform transcript prefix of length $h$ and traverse its remaining subtree exhaustively. A measured depth-$d$ count receives weight $2^{\min(d,h)}$. The full-word run uses 192 prefixes at $h=20$ for each of 64 outputs. The packed run uses 128 at $h=42$. Multiplying the measured mean shard time by $2^h$ projects a single-worker pass using that partition, including repeated prefix setup. The timing seed was 3721805. All confidence intervals use 50,000 pair-level percentile bootstrap resamples of arithmetic means or aggregate rates. They include sampled-prefix or particle noise and between-output variation. Their population coverage is approximate. [Statistics and raw results](/home/Matthew/claude-code/mycelium/decoration/waves/deco_w2_xoro_sub38_crusher/results/statistics.json) · [Estimator summaries](/home/Matthew/claude-code/mycelium/decoration/waves/deco_w2_xoro_sub38_crusher/stats.py)

Each compiled decoder recovered 512/512 planted native transcripts and agreed with all-leaves enumeration on 12 complete ten-free-bit suffixes. The compiled and affine decoders returned identical solution sets on 48 additional restricted trees per observation, half from planted prefixes and half from uniform prefixes. For each observation the adaptive decoder also matched direct native enumeration on 24 fibers with 16 free original-state bits. These checks exercise both signed packing and unconstrained native 128-bit state recovery. Trial states were sampled directly from the 128-bit state space. [Verification program](/home/Matthew/claude-code/mycelium/decoration/waves/deco_w2_xoro_sub38_crusher/verify.py) · [Validation output](/home/Matthew/claude-code/mycelium/decoration/waves/deco_w2_xoro_sub38_crusher/results/final-validation.txt)

## Reproduction

Run from this directory. Numeric inputs accept decimal or hexadecimal. An optional restriction fixes the first bits in the selected schedule, with its earliest decision in the prefix word's least significant bit.

```sh
make -j2 all
make check
./xoro2_solver solve 0xd8e2ccd2b51b1139 0x5fe7c3ca0e577218
python3 -B sweep.py --seed 804223 --workers 8 --pins 10
./conditional full.order solve 0xd8e2ccd2b51b1139 0x5fe7c3ca0e577218 30 0 0 10
./packed_solver solve 1 1 58 0
./conditional_packed trained-packed.order solve 1 1 58 0 0 10
./conditional_packed packed-static.set check 256 0 783315
python3 -B stats.py
```

The checked-in schedules fix the measured policies. The compiler reads the Wave 1 native model and source guess coordinates. The C++ binaries require no SAT backend. The adaptive executable reads its matching model, output-offset table and schedule coordinate table from this directory. [Build targets](/home/Matthew/claude-code/mycelium/decoration/waves/deco_w2_xoro_sub38_crusher/Makefile)
