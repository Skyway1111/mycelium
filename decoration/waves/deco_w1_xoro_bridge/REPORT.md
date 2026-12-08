# Decoration seed reversal from truncated xoroshiro128++ outputs

**For one chunk with at least one odd coordinate, the best complete world-seed search established here still tests $2^{59}$ candidates.** Two full raw generator outputs admit a different result. Reordering PseudoGravity’s guesses and rejecting inconsistent prefixes takes an estimated $2^{38.53}$ search nodes on eight planted native output pairs. For four truncated outputs supplied separately as the odd words $(a,b)$, I obtained a complete $2^{65}$-transcript state decoder. The optimal exponent for that observation remains open.

| Observation available | Reproducible result | Unit |
|---|---:|---|
| Two consecutive full raw words | 40 guessed bits, 600 inferred bits | Certified CUDA reconstruction per transcript |
| Same two full words, reordered guesses | $2^{38.53}$ | Estimated visited binary-tree nodes including failures |
| Exact odd $(a,b)$, no seed equation | At most $2^{65}$ | Guess transcripts, polynomial work per transcript |
| One decoration seed, $v=\min(\nu_2(x),\nu_2(z))$ | $2^{\max(0,59-v)}$ | Complete world-seed candidates |
| Full decoration seeds at $(x,z)$ and $(2x,2z)$ | Six shift-XOR rounds and a final XOR | Exact world seed |
| Full seed at a primitive chunk and upper 32 bits at its double | $2^{27}$ | Complete world-seed candidates |

## What the two-full-word solver proves

Write $L_i,H_i,A_i,I_i,B_i$ for CUDA’s `lo,hi,ca,is,cb` at bit $i$ of one step. $A_i,B_i$ are carries **out** of column $i$. Take $A_{-1}=B_{-1}=0$, $j=(i-17)\bmod64$, and $m$ as Boolean majority. For each of steps 1 and 2 the exact four constraints per column are

$$
I_i=L_i\oplus H_i\oplus A_{i-1},\quad A_i=m(L_i,H_i,A_{i-1}),\qquad
O_i=L_i\oplus I_j\oplus B_{i-1},\quad B_i=m(L_i,I_j,B_{i-1}).
$$

Writing $T_i=L_i\oplus H_i$ in step 1, the two inter-step constraints are $H'_i=T_{(i-28)\bmod64}$ and $L'_i=L_{(i-49)\bmod64}\oplus T_i\oplus [i\ge21]T_{i-21}$. These equations specify all ten 64-bit vectors and both observed words. Carries out of bit 63 appear in the CUDA arrays even though machine addition discards them.

| Guess index, inclusive | CUDA vector | Bit indices in source order |
|---|---|---|
| 0–1 | S1_lo | 51, 19 |
| 2–5 | S1_hi | 47, 36, 33, 1 |
| 6–11 | S2_lo | 50, 40, 39, 33, 32, 15 |
| 12–20 | S2_hi | 60, 58, 45, 43, 41, 18, 16, 12, 0 |
| 21–24 | S1_ca | 46, 29, 14, 12 |
| 25–32 | S1_is | 63, 50, 49, 47, 35, 31, 14, 0 |
| 33–34 | S2_ca | 32, 14 |
| 35–36 | S2_is | 48, 18 |
| 37–39 | S2_cb | 49, 31, 14 |

The machine-checkable certificate parses every generated assignment, checks all reads precede their uses, checks each of the 216 carry assignments by its complete truth table, and reduces all 384 generated XOR assignments against the rank-384 span of the primitive parity equations. Induction in source order proves reconstruction for **every** real state on its true 40-bit transcript. The remaining 40 carry identities check whether an arbitrary transcript is consistent. Random native states also passed bit-for-bit checks of all 640 array entries. [CUDA source](/home/Matthew/claude-code/mycelium/decoration/ref/from2nextlongs.cu:152) · [Circuit and certificate](/home/Matthew/claude-code/mycelium/decoration/waves/deco_w1_xoro_bridge/cuda_graph.py)

Lean’s `LowDetermines 45` identifies a state within a two-output collision fiber when the **specific** low 45 bits of $L$ are supplied. A collision agrees through bit 43, and witnesses exist for every one-bit deletion from that prefix. The executable `revState19` tries the remaining $2^{19}$ high parts, using $H=\operatorname{ror}_{17}(O_1-L)-L$. Enumerating every low prefix with that implementation costs up to $2^{64}$ trials. `pseudogravity_Decomposition` proves a slice-wise forward identity. The CUDA decoder instead guesses 21 state bits across two steps, ten intermediate sum bits and nine carries. Its mixed coordinates escape the single-prefix restriction. All 45 mask-deletion witnesses and the low-44 collision were replayed here. The Lean source contains the `bv_decide` proof for 45, which I inspected without rebuilding Lean. [Lean proof](/home/Matthew/.t3/userdata/attachments/a26339b2-c49d-485b-9027-1191207dca93-88b7a56a-0ac3-43e8-b97d-7610be449dee-lean.lean:551) · [Executable high-part search](/home/Matthew/.t3/userdata/attachments/a26339b2-c49d-485b-9027-1191207dca93-88b7a56a-0ac3-43e8-b97d-7610be449dee-lean.lean:1030)

Blackman and Vigna’s Proposition 7.2 gives one-dimensional equidistribution for the two-word ++ generator and derives the same single-output unscrambling identity. Its hypotheses do not establish two-word bijectivity or four-high-half inversion complexity. In the attachment, `nextLongJ` returns the state after only the first transition, while `decorationSeed` correctly calls `nextLongJState` twice and advances four times. `decorationRev` is a noncomputable image retraction. [Paper, §7.1, Proposition 7.2](https://arxiv.org/pdf/1805.01407v4) · [Lean decoration definition](/home/Matthew/.t3/userdata/attachments/a26339b2-c49d-485b-9027-1191207dca93-88b7a56a-0ac3-43e8-b97d-7610be449dee-lean.lean:938)

## Four upper halves with the two forced odd bits

For packed odd word $v$, the first raw upper half is $((v\gg32)+v_{31})\bmod2^{32}$. The second is $v\bmod2^{32}$ with its bit 0 unknown. Thus the four observed raw intervals start at **32, 33, 32, 33** and end at 63. Across the entire $2^{128}$-state space the mean number of preimages over all $2^{126}$ labels is exactly four, including empty labels in the average. The size of a given or planted fiber can differ.

The observed bit at position $i$ yields the linear state row
$$
L_i\oplus L_{i-17}\oplus H_{i-17}=O_i\oplus A_{i-18}\oplus B_{i-1}.
$$
Every $L,H$ bit at every step is a known binary linear form of the original state. The right-hand side becomes known when the two incoming carries are available. The carry-conditioned row ranks are 128 for two full words, 127 for four full upper halves, and 126 for the odd-packed case. Even the rank-126 system needs the carry values to expose its right-hand side.

The decoder starts three observed intervals, guesses their six incoming carries, and processes 69 observed columns. At a column it imposes the known parity above, guesses independent operand forms still needed to evaluate both outgoing majorities, and maintains an augmented GF$2$ basis. The last column needs only its parity. The selected schedule acquires **69 independent observed rows and 59 independent operand guesses**, spanning all 128 initial state bits. Six boundary guesses bring the total to 65. The schedule uses raw steps 1, 2, 3 in zero-based numbering. The final test checks all four observed intervals and all guessed boundaries. Every true state supplies one valid transcript, and the linear basis reconstructs it. Literal completion of the missing bits of the first raw pair followed by the CUDA decoder would take $2^{32+33+40}=2^{105}$ trials.

The dynamic program searches interleavings of contiguous intervals from the supplied starts. The enumerator passed 100 native planted transcripts and exhaustively agreed with all solutions on four fibers with eight free state bits. It is available as `enumerate_states(a,b,pins=())`. The 65-bit upper bound leaves a 25-bit gap to the published full-word guess width. A better four-step schedule or a different inversion algorithm could close it. [Decoder and rank checks](/home/Matthew/claude-code/mycelium/decoration/waves/deco_w1_xoro_bridge/window.py) · [Schedule search](/home/Matthew/claude-code/mycelium/decoration/waves/deco_w1_xoro_bridge/order.cpp)

For three planted instances with the same random original-state positions disclosed in each comparison, CaDiCaL 1.9.5 used 14, 53, 37 conflicts on full words with 64 bits disclosed, and 1,368, 662, 729 on the four truncated words. With 96 disclosed these counts were 0, 0, 0 and 23, 35, 9. Without disclosed bits both encodings reached the 10,000-conflict budget on all three instances. These are measured conflicts to a first solution or the stated cap. They do not establish an optimal search exponent. [CNF experiment](/home/Matthew/claude-code/mycelium/decoration/waves/deco_w1_xoro_bridge/sat.py)

## Early conflicts and cut-based joins

For two full words I encoded the primitive constraints and all generated XOR identities as CNF. Unit propagation can reject a prefix when two equal majority inputs force a disagreeing carry. The guess order was trained on one separate output pair and evaluated on eight held-out pairs generated from random 128-bit states.

| Policy | Estimated log₂ visited nodes | 95% interval | log₂ propagation calls |
|---|---:|---:|---:|
| Original guess order, contradictory prefixes pruned | 40.727 | 40.720–40.733 | 40.727 |
| Reordered guesses, same pruning | 38.530 | 38.500–38.560 | 38.530 |
| Reordered, value-dependent choice among two splits for final five bits | 38.520 | 38.490–38.549 | 39.059 |

A node includes the root or one tested child, even if it immediately conflicts. A full unpruned binary tree has $2^{41}-1$ nodes and $2^{40}$ leaves. The reordered policy costs an estimated **1.47 bits fewer nodes than the CUDA leaf count**, or 2.47 bits fewer than the full tree’s node count. Dynamic lookahead bought little additional pruning and increased calls. Neither comparison measures GPU throughput or CPU seconds at full scale.

For fixed order the exact node count is $1+2\sum_{k=0}^{39}2^k p_k$, where $p_k$ is the fraction of length-$k$ prefixes surviving propagation. Sample $k$ proportional to $2^k$, then sample a uniform prefix. The dynamic variant counts the tail exhaustively below sampled 35-bit prefixes. Each estimate used 160,000 prefix draws, with an additional 160,000 tail draws for the dynamic case. Hoeffding intervals cover Monte Carlo error for the arithmetic mean over **these eight output pairs**. Output-to-output population uncertainty is separate. [Estimator, training procedure and dynamic branching](/home/Matthew/claude-code/mycelium/decoration/waves/deco_w1_xoro_bridge/tree.py)

For the carry-cut MITM I tested a specific eager two-list method. Each side owns 32 bit positions of both state words at each of the two steps. It projects the exact linear transition, enforces its local adders and output bits, then joins matching crossing wires and carries. If $r$ is the rank of the opposite initial half’s contribution to a side’s second state, the projected local two-step state has dimension $64+r$. There are only 64 local observed bits. For uniform independent full-word labels, the expected number of locally admitted projected states is at least $2^r$, pooled over all boundary transcripts. For the literal wire-cut version let $d$ count imported rotated inner-sum bits across both steps. Each fixed local projected state admits at least $2^d$ distinct local labels before the join. Fix local incoming carries at each interval, vary those independent imported bits, and use invertibility of addition on each local interval. The list bound strengthens to $2^{r+d}$.

| Balanced partition class | Oriented choices checked | Minimum larger-side log₂ bound, transition alone | With independent imported rotation wires |
|---|---:|---:|---:|
| One interval, aligned steps | 64 | 43 | 77 |
| One interval, independent step offsets | 4,096 | 32 | 66 |
| Two intervals per side, aligned steps | 30,752 | 35 | 70 |

All three literal wire-cut methods exceed $2^{40}$ local materializations on average over uniform labels. The lower ranks 32 and 35 explain why transition rank alone cannot dismiss a more sophisticated join. The bound assumes explicit local projected states and independently imported wires. A compressed representation that incorporates cross-cut constraints earlier, arbitrary per-word partitions, and planted-target list sizes remain open. [Exact cut enumeration using the reference transition](/home/Matthew/claude-code/mycelium/decoration/waves/deco_w1_xoro_bridge/cuts.cpp)

## Composing with the seed mixer and the chunk equation

Write $x=c_x,z=c_z$ and $a=1+2A,b=1+2B$. Then
$$
D\oplus s=16(x+z)+32(xA+zB)\pmod{2^{64}}.
$$
Consequently $k=\min(64,5+v)$ low seed bits are fixed by $s\equiv D\oplus16(x+z)\pmod{2^k}$, with $v=\min(\nu_2(x),\nu_2(z))$ and $\nu_2(0)=\infty$. The image of $32(xA+zB)$ is exactly the multiples of $2^k$ modulo $2^{64}$. Thus the bound is sharp **for this arithmetic stage with arbitrary odd multipliers**. Exhaustive forward verification of all remaining seeds takes $2^{64-k}$ candidates. A single $(2^{20},0)$ observation already gives $2^{39}$. The origin gives $s=D$.

For primitive coordinates, all $2^{126}$ full odd pairs are arithmetically possible before using the mixer. Each determines $s$ uniquely from $D$. Conversely, each compatible **fixed** seed has exactly $2^{67}$ full odd pairs, or $2^{59}$ effective pairs when the top four bits of each multiplier are discarded. More generally there are $2^{126-(64-k)}$ full pairs per compatible seed. This is why even an instant state inverter for separately supplied multipliers does not furnish a single-chunk search bound. If both multipliers and $D$ are actually supplied, a single application of the chunk equation gives $s$ directly. [Executable arithmetic checks](/home/Matthew/claude-code/mycelium/decoration/waves/deco_w1_xoro_bridge/verify.py)

An already recovered state filters to the seeded manifold in constant work. Compute $u=\operatorname{unmix}(L)$, accept if $H=\operatorname{mix}(u+G)$, then return $u\oplus\mathrm{silver}$. The 24-wave $2^{56.5}$ bound accepts a supplied binary linear observation matrix **and target** of the two mixed words under its uniform-target model. A decoration seed provides a seed-dependent nonlinear right-hand side. The archive’s degree results concern its pre-final-xorshift mixer $F$. Transferring those bounds would require deriving the appropriate observation or a new reduction. [Prior campaign, formulation and bounds](/home/Matthew/claude-code/mycelium/xsetseed/MATH_AND_WAVES.md:7) · [Mixer inverse](/home/Matthew/claude-code/mycelium/decoration/waves/deco_w1_xoro_bridge/model.py)

I tested the first extra bit needed by a primitive chunk. Up to a known constant its multiplier contribution is $(x\bmod2)a_1\oplus(z\bmod2)b_1$, where $a_1,b_1$ are bit 33 of raw steps 1 and 3. On the fixed low-five-zero seed plane, all three nonzero coefficient choices have single-bit influence witnesses for every free seed coordinate 5 through 63. Each has **degree at least 20** on this plane, certified by odd parity on a $2^{20}$-point coordinate face. For chunks $(1,0),(0,1),(1,1)$, fixing the low 12 decoration bits to 3440, 2704, 2048 respectively still gave full affine rank **128** on native seeded states, using 129, 130, 132 witnesses. These particular partial observations imply no nonconstant linear equation on the raw state, even when the lower five seed bits are supplied. The complete 64-bit condition could behave differently. Bounded Z3 runs on two native single-chunk instances exhausted one million resource units with 59 free seed bits, and also with eight free bits. This evidence rules out a simple low-to-high lift or direct partial-observation linearization in the tested cases. A generic sub-$2^{59}$ algorithm and an unrestricted lower bound both remain open. [Degree and rank certificates calling the C++ reference](/home/Matthew/claude-code/mycelium/decoration/waves/deco_w1_xoro_bridge/composed.cpp) · [Seeded SAT experiment](/home/Matthew/claude-code/mycelium/decoration/waves/deco_w1_xoro_bridge/seed_sat.py)

## Which additional observations change the cost

- **A chunk and its double.** Put $Y=16(xa+zb)$. Then $D_1\oplus D_2=Y\oplus(Y\ll1)$. Recover $Y$ by applying `Y ^= Y << j` for $j=1,2,4,8,16,32$ modulo $2^{64}$, then $s=D_1\oplus Y$. For any even multiplier $m$, $Y\mapsto Y\oplus mY$ is bijective, since each bit of $mY$ depends only on lower bits of $Y$. This needs two nonzero chunks and works for every seed.
- **Nearly scaled locations.** If the second coordinates equal $m(x,z)+(e,f)$ for even $m$, the offset term is $16(e+f)$ modulo $2^{\min(64,5+\min(\nu_2(e),\nu_2(f)))}$. Apply the same bit lift with that known offset to recover the corresponding low seed bits exactly.
- **Two general chunks.** If the two coordinate rows have odd determinant, fixing a compatible $s$ uniquely determines $a,b\bmod2^{60}$ by a two-by-two modular solve. Every $s$ with the common forced low bits gives such an odd pair. Hence two independent rows alone need not reduce the arithmetic seed count below $2^{59}$. The seeded manifold can still reject candidates.
- **Three arbitrary chunks with independent parity rows.** If the three rows $(x_i,z_i,1)\bmod2$ have rank three, lift $a,b,s\gg4$ one bit at a time. At each column the previous bits fix all carries and the same invertible three-by-three binary matrix determines the three new bits. Sixty lifts recover $s$ and the effective multipliers.
- **Partial observations.** At a primitive chunk, just the upper 32 bits of the doubled chunk give 32 independent equations on $s$ through $D_2\oplus(2D_1)=s\oplus(2s)$. Together with the five known low bits the rank is 37, leaving $2^{27}$ seed checks. At $(1,0)$, supplying the upper 32 bits of raw step 1 reveals the low word of $a$ after forcing oddness, hence the low 36 seed bits and a $2^{28}$ scan. A feature generated solely by reseeding from the already known $D$, with fixed known feature inputs, is a deterministic function of $D$ and adds zero information. The generating state and bit positions matter for any claimed feature-based saving. [Implementations, rank checks and reference comparisons](/home/Matthew/claude-code/mycelium/decoration/waves/deco_w1_xoro_bridge/verify.py)

## Reproduction

Run from this report’s directory. The core checks use standard Python, C++20 and a compiler supporting 128-bit unsigned integers. `verify.py` compiles the original C++ with wrapping arithmetic and compares all three printed values on 128 native cases, including signed packing and negative coordinates. GPU use was zero.

```sh
python verify.py
python cuda_graph.py
python window.py
mkdir -p .build
for name in cuts order composed; do
  c++ -std=c++20 -O2 -fwrapv "$name.cpp" -o ".build/$name" && ".build/$name"
done
```

The optional SAT runs used CPython 3.12, `python-sat==1.9.dev26` and `z3-solver==5.5.0.0`. The published node counts refer to Glucose 4 propagation and CaDiCaL 1.9.5 supplies the separate conflict counts.

```sh
python -c 'import z3; print(z3.get_version_string())'
python sat.py
python tree.py --train
python tree.py --outputs 8 --draws 20000
python seed_sat.py
```
