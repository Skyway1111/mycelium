# Reversing Minecraft xSetSeed from 64 linear observations

## Verdict

For dense full-rank observations I found no classical algorithm below $2^{55}$ equivalent seed evaluations. The best general worst-case upper bound obtained here still examines $2^{64}$ candidates. Several proposed reductions fail for mathematically identifiable reasons. None gives an unconditional lower bound on this explicit permutation-pair problem for full-rank $M$.

For a consistent matrix of rank $r$, a deterministic algorithm examines exactly
$$
  2^d,\qquad d=64-r+\min(\operatorname{rank} M_L,\operatorname{rank} M_H).
$$
The gain is genuine when one half has low rank. A 24-bit example took 1,024 candidates, found both seeds, and beat exhaustive search by 2,611× in the same Python/NumPy implementation. A full-width rank-$(64,14)$ example required 16,384 candidates. A dense full-rank matrix can have $d=64$. All times are CPU wall times from this checkout of the experiments. [Solver](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_math/rank_solve.py) · [results](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_math/rank.json)

There is a separate, unconditional output-size obstruction under the literal specification. For $M=0,t=0$, all $2^{64}$ seeds must be emitted. A promised full-rank matrix or a symbolic answer changes that argument. The analysis below treats full-rank matrices, including instances with both halves invertible. The supplied problem statement is the source for scoring and constraints. The public bounty repository currently has a two-line README. The mixer constants and state transition match Cubiomes. [Bounty repository](https://github.com/MinecraftAtHome/xoroshiro-bounties/tree/da314ba2c26864116bc4fcc48fee3d82833e0109) · [Cubiomes source](https://github.com/Cubitect/cubiomes/blob/master/rng.h)

## Exact solver for low-rank halves

Write $L,H$ for the folded column maps. Work in the quotient of the syndrome space by $\mathrm{im}(H)$, with quotient map $Q$. The possible left outputs are exactly the solutions of $QLx=Qt$. The rank of $QL$ is $r-\operatorname{rank}H$. Gaussian elimination supplies a point and a kernel basis, or proves inconsistency. Every remaining left output determines one seed because the mixer is a permutation.

1. Choose the side that minimizes the projected solution dimension. Solve the corresponding affine system.
2. Enumerate its elements. For the left side, compute $u=F^{-1}(x_L)$ and $x_H=F(u+G)$. For the right side, compute $u=F^{-1}(x_H)-G$ and $x_L=F(u)$.
3. Check the original folded syndrome, then emit $u\oplus C_S$. Each solution has exactly one enumerated branch output. This proves completeness and prevents duplicates.

Each candidate takes two inverse constant multiplications, two forward multiplications, the inverse/forward shift-XORs, the offset, and syndrome evaluation. The implementation uses at most eight byte-table probes per 64-bit matrix half plus $\lceil d/8\rceil$ to expand the projected basis. Batches contain at most 65,536 candidates. A streaming Gray traversal can maintain the known output and its syndrome by XORing two stored columns at each step. Preprocessing is polynomial in $n$, with $O(n^3)$ bit operations sufficient. Candidate counts are exact. Timing depends on the choice of traversal and hardware.

| Width | Rank $L,H$ | Candidates | Brute candidates | Complete answers | Projected time | Brute time |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 16, 6 | 64 | 65,536 | 1 | 0.119 ms | 2.93 ms |
| 20 | 20, 8 | 256 | 1,048,576 | 3 | 0.150 ms | 35.3 ms |
| 24 | 24, 10 | 1,024 | 16,777,216 | 2 | 0.212 ms | 555 ms |
| 64 | 64, 14 | 16,384 | $2^{64}$ | 1 | 1.58 ms | — |

The 24-bit seeds are `0xdb7835` and `0xfe23f3`. The full-width synthetic target `0x127b87d3de7df40e` has the unique seed `0x85a4b44ee1a8da96` by complete projected enumeration. Independent brute force verified every result through 24 bits. The 24-bit candidate reduction is $2^{14}$, while its measured time reduction is $2^{11.35}$. Each timing is a single run. The solver's verification and four demonstrations together peaked at 40,244 KiB RSS. The input adapter accepts a JSON object with `columns` (the 128 packed syndrome columns in the problem's MSB-first order) and `target`. Integers and hexadecimal strings are accepted. Invoke `python rank_solve.py --matrix instance.json`. [Implementation](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_math/rank_solve.py) · [measurements](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_math/rank.json)

## How far a low-bit equation reaches

Let $A_h(z)=z\oplus(z\gg h)$ and $F=K_2 A_{27} K_1 A_{30}$, with multipliers acting modulo $2^{64}$. Odd multiplication preserves prefix precision and has ones on its binary dependency diagonal. A prefix of $y_1$ of length $d<64$ determines exactly the first $\max(0,d-27)$ consecutive bits of $x$ when the rest of $y_1$ is unrestricted. The next bit contains the missing $y_{1,d}$ with coefficient one when $d\ge27$.

```text
Forward, reporting the wires needed for p low output bits

x[0:p)  ← odd K2 ← w[0:p)
                      ← y1[0:p) XOR y1[27:min(27+p,64)), zero-padded
                      ← odd K1, v[0:min(27+p,64))
                      ← u[0:d) and u[30:min(30+d,64)), d=min(27+p,64)

Backward, reporting dependencies of individual bit i

x → w=K2⁻¹x
    y1[i]=w[i] XOR w[i+27] XOR w[i+54]
       → v=K1⁻¹y1
         u[i]=v[i] XOR v[i+30] XOR v[i+60]
Indices ≥64 contribute zero.
```

For forward output bit $j$, its exact set of essential raw input bits is
$$
 [0,p)\ \cup\ [30,\min(64,30+p)),\qquad p=\min(64,j+28).
$$
The dependency cone gives this upper bound. Explicit single-bit flips attained every allowed dependency, providing finite witnesses for the matching lower bound. For $F^{-1}$, every one of the 4,096 input/output coordinates has a witness. For $F(u)\oplus F(u+G)$, bit $j$ has exactly the first $\min(64,j+57)$ raw input bits as essential variables. For $j\le6$, the highest wire $u_{j+57}$ enters each branch once, linearly, and cancels. Addition by $G$ is triangular and also has coefficient one on this wire. The remaining possible dependencies all have witnesses. These are Boolean support statements, independent of the frequency of a particular flip. [Verified diagram](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_math/dependencies.html) · [witness generator](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_math/math_probe.py) · [support masks](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_math/full.json)

Let $E$ be any forbidden set of output coordinates. The dimension of the independent observation rows supported outside $E$ is exactly $r-\mathrm{rank}(M_E)$. With both low prefixes of length $p=32+b$, a full-rank $M$ gives at least $2b$ equations. If the matrix rank is smaller, subtract the redundant rows. Retaining different windows is handled by the same formula.

For the explicit folded matrix $[I\mid J]$, where $J$ reverses bit order, no observation is supported on the bottom 32 bits of both words. For equal $y_1$-prefix depths the first guaranteed equations arrive at depth 60, when each word yields 33 output bits. An enumeration that materializes every $d$-bit single-branch prefix before testing these projected equations can face $2^{60}$ prefixes. This is a floor for that enumeration order. Specifying $p$ linear combinations $w_i=y_{1,i}\oplus y_{1,i+27}$ directly takes only $p$ bits and leads to a different search.

At depth 55 the known low outputs have length 28, leaving 72 hidden columns. For independent uniform matrix entries the probability of any usable nonzero row combination is at most $(2^{64}-1)2^{-72}<1/256$, by the union bound. In 256 sampled full-rank instances, 254 had no equation and two had one. At depth 59, 70 still had no equation, 145 had one, and 41 had two. [Exact row ranks](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_math/hulls.json)

### Middle-out and basis changes

I also computed the actual affine hull of the completed syndromes on each slice. Its rank answers a stronger question than checking known individual output coordinates. If the hull rank is 64, every possible target passes every affine consistency test on that slice, even a test chosen after seeing the slice.

For one dense full-rank matrix, I sampled 12 fixed assignments at each depth for each of seven coordinate choices. These fixed low or high raw input bits, low $v_L$, low or high $y_{1,L}$, low $x_H$, or a combination of low $y_{1,L}$ and high $u$. I enumerated every remaining assignment. At depths 52, 55, 56 and 57, all 336 tested projected hulls had rank 64. At depth 55 the paired 128-bit hull had rank 100 on all tested low-$y_1$ slices and 73 on all low-$x_H$ slices. Projection removed the constraints in both cases. At depth 58 there are only 64 completions, bounding their affine dimension by 63. At depth 59 all tested hulls had dimension 31 for 32 completions. Forming a hull by enumerating all completions already pays their evaluation cost. These are certificates for the tested slices and one matrix. [Experiment](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_math/hulls.py) · [all depths and widths](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_math/hulls.json)

## Meet-in-the-middle and transforms

Split the 30 uncertain low bits into contiguous chunks $i,j$ and fix the upper 34 raw bits, the carry into the second chunk and the carry into bit 30. This gives genuine modular addition separability in round one on each branch. Within each chunk an XOR with a fixed mask is affine over $\mathbb F_2$. As a function of the whole low integer it generally fails to be affine over $\mathbb Z/2^{64}$.

For the output pair $P=(F(u),F(u+G))$, form its anchored mixed difference
$$
 D(i,j)=P(i,j)\oplus P(i,0)\oplus P(0,j)\oplus P(0,0),
$$
where zero labels the base element of a chunk. A mask $m$ has a two-list XOR decomposition $mP=a(i)\oplus b(j)$ exactly when it annihilates all $D(i,j)$. This characterizes **every linear observation mask** at once. The test fixes the top bit of each chunk to keep both carries constant on a Cartesian product.

| Word width | Low split | Dimension of paired mixed differences | Largest possible |
|---:|---:|---:|---:|
| 16 | 4 + 4 | 32 | 32 |
| 24 | 5 + 6 | 48 | 48 |
| 32 | 7 + 8 | 64 | 64 |
| 64 | 15 + 15 | 128 | 128 |

Four independently chosen upper words at each width reached the indicated rank. At 64 bits, each run needed just 1,024 sampled rectangles to certify full span. The 8+22, 10+20, 12+18 and reversed versions also attained rank 128 in each of four trials. The sampled modular mixed differences vanished in round one on both branches. In the 64-bit balanced run all 1,024 were nonzero on each branch after round two, for each upper word. Thus exact single-entry-per-chunk XOR joins fail for every nonzero row on these slices, including after row-basis changes. [Experiment](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_math/math_probe.py) · [balanced rectangles](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_math/rectangle.json) · [unbalanced rectangles](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_math/rectangle_splits.json)

A stronger test uses $S_{ij}=(-1)^{mP(i,j)}$ for one explicit dense paired mask. Row/column sign normalization gives a matrix whose first row and column are ones. Subtract the first row and divide the other rows by $-2$: the lower matrix is precisely the binary anchored mixed difference for this mask. Consequently $\mathrm{rank}_{\mathbb R}(S)\ge 1+\mathrm{rank}_{\mathbb F_2}(D)$. On a complete $16{,}384\times16{,}384$ fixed-carry square at full word width, the binary rank was 16,382. Any exact sum of real rank-one chunk factors for this sign observable therefore takes **at least 16,383 terms**. This bound concerns factorization across these two index sets. A full-rank transform can still have a fast structured implementation. [Exact native computation](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_math/split_rank.cpp) · [result](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_math/split_rank.json)

In the inverse parameterization choose an invertible dense $B$, set $x_L=Bx_H\oplus t'$, and test $D=F^{-1}(x_H)-F^{-1}(x_L)$. Across the low/high 32-bit split of $x_H$, the XOR mixed differences of $D$ had rank 64 for four sampled $B,t'$. The modular mixed differences were odd in 520, 511, 506 and 546 of 1,024 samples. Thus the arithmetic expression fails even modulo two to split additively on these instances. Every raw $x_H$ bit had a witnessed influence on its least significant bit. [Inverse tests](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_math/inverse_probes.py) · [results](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_math/inverse.json)

For a basic biclique test I also checked independent one-bit XOR differences in opposite low chunks. At width 16 all 65,536 raw bases and all 16 possible bit pairs gave zero jointly affine output rectangles, although the left branch alone had 36 oriented successes. At width 64 all 225 bit pairs on 16,384 sampled bases gave zero jointly affine rectangles in 3,686,400 oriented trials. This tests single-bit input trails requiring an exactly affine output pair. More general internal trails can have different conditions. [Biclique experiment](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_math/bicliques.py) · [counts](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_math/bicliques.json)

A direct WHT of a length-$2^{30}$ array uses $30\cdot2^{29}$ butterflies and first needs the truth table. The natural transform does more than the $2^{30}$ inner evaluations for one fixed upper word if each table entry is computed directly. Dissection and 3SUM/4SUM need independently generable list elements and a low-cost matching key. The rectangle results identify the missing key for the direct split. Memory alone also constrains a balanced 32+32 meet: $2^{32}$ eight-byte records already occupy 34.36 GB, before indexing or a second word. A different separator or recursive representation remains a mathematical possibility.

## Differential, linear and degree measurements

The small-width family truncates the constants and rounds both shifts to the nearest proportional width, with ties upwards. The final linear shift is folded everywhere. Values below refer to $F$, its inverse, or the explicitly identified paired observable. At 8 bits the middle shift is just three positions and one output bit is exactly linear.

| Width | Degree of forward bit 0 | Degree of inverse bit 0 | Degree of bit 0 of $F(u)\oplus F(u+G)$ | Best absolute forward-bit-0 Walsh correlation |
|---:|---:|---:|---:|---:|
| 8 | 1 | 5 | 7 | 1 |
| 16 | 5 | 15 | 15 | 0.375 |
| 20 | 6 | 19 | 17 | 0.375 |
| 64 | **25** | ≥31 | **57** | **0.0302283764** |

**The paired low bits have exact degrees 57 through 63.** Write $k=57+j$ for $0\le j\le6$. The unique path through both right shifts and the diagonal bits of both odd multipliers gives
$$
 F_j(u)=u_k\oplus h(u\bmod 2^k).
$$
Pair this expression at $u$ and $u+G$. The resulting function of the low $k$ variables equals the carry into bit $k$, XOR a constant and $h(z)\oplus h(z+G\bmod 2^k)$. In the XOR sum over all $2^k$ assignments, the two copies of $h$ cancel by permutation. The carry occurs on exactly $G\bmod2^k$ assignments, an odd number. The truth-table XOR is therefore one. It is the ANF coefficient of the monomial containing all $k$ variables. The cone gives the matching upper bound $k$. The same proof at width $n$ gives degree $a+b+j$ whenever $a+b+j<n$. All nonzero masks confined to these seven paired differences inherit the highest included degree because the degrees are distinct. The proof constrains degree-based linearization. A single comparator can already have maximal algebraic degree.

For inverse bit zero at full width, XORing every inverse on the 31-dimensional low-bit cube with base `0x7b9f45f200000000` gives `0x707ee3197735e927`. The odd result proves degree at least 31. [Native cube verifier](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_math/degree.cpp) · [cube certificate](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_math/degree.json)

For the full-width forward result, in $v=A_{30}u$ coordinates the bit is $v_0\oplus(K_1v)_{27}$. Setting $v_{27}=0$ leaves 27 variables. Restoring it adds a single linear term. A packed Möbius transform of the entire restricted function gives degree 25, including monomial mask `0x3efffff`. An invertible linear input substitution preserves degree. A complete WHT of the same $2^{27}$ entries yields maximum absolute coefficient $4{,}057{,}184/134{,}217{,}728$. The signed coefficient for raw input mask `0x034dd2d2cd374b4b` is negative. The best affine predictor for this isolated bit is correct with probability 0.5151141882 for uniform $u$. Low-bit degree or correlation at widths 16 and 20 gives a misleading picture of this 64-bit observable. Peak memory was 544,612 KiB. [Exact degree and LAT calculation](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_math/lowbit.cpp) · [certificate](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_math/lowbit.json)

At width 8, exhaustive XOR DDT maxima over nonzero input differences were 128/256 for the left mixer, 24/256 for the XOR of the two branches, and 18/256 for the complete ordered difference pair. At width 20 and input difference $2^{19}$, the corresponding exact DDT row maxima were 1,734, 58 and 6 per 1,048,576 seeds. Four dense paired output masks had maximum absolute Walsh coefficients 5,176, 4,948, 5,220 and 4,996 over every nonzero input mask at that width. Full small-width spectra are computed per selected output mask or input difference as labeled in the data. [Exact scaled results](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_math/exact.json)

At 64 bits, each of four fixed XOR input differences gave 262,144 distinct paired output differences in 262,144 uniform samples. Mean left Hamming distance varied from 29.55 to 32.50. For rotations by 1, 13 and 32 bits, the left mixer alone rotated exactly in 8,187, 0 and 0 samples respectively. Requiring simultaneous rotation of the offset branch yielded zero successes for all three rotations. Sixteen dense input/output-pair Walsh probes gave absolute empirical correlations through $1266/262144=0.00483$. Under independent uniform sampling, Hoeffding's inequality gives a simultaneous 99.9% error radius of 0.00890 for these 16 fixed probes. This samples a tiny fraction of all masks and differences. All claimed solver guarantees come from exact enumeration, independent of empirical bias. [Full-width samples and cube masks](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_math/full.json) · [generator](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_math/math_probe.py)

## Carry patterns and a rigorous lattice obstruction

For $u+G$, the raw XOR difference is $G\oplus c$, with $c$ the vector of incoming carries. At bit $i$, if $c_i=g_i$, the outgoing carry is fixed. Otherwise it equals the seed bit $u_i$. The last outgoing carry is discarded. A two-state dynamic program counts paths by their number $k$ of free carry decisions, so each such pattern has probability $2^{-k}$. For the actual constant there are **50,060,120,989** patterns, entropy **30.8012 bits**, and the most probable individual pattern has mass $2^{-20}$. Covering 99.9% of uniformly distributed seeds requires at least **30,669,018,860** patterns. Exhausting all patterns leaves $2^{64}$ raw members in total. Bias coverage of uniformly chosen seeds gives no completeness guarantee for an arbitrary fixed syndrome. [Exact carry histogram](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_math/carry.json)

This concentration partly survives the first multiplier in the modular-difference domain. On the 20-bit family the modular first-round difference has only 4,428 distinct values, while the final XOR difference has 659,136. Recording both the raw XOR difference and the final XOR difference distinguishes 1,044,037 classes among 1,048,576 seeds. These toy counts motivate testing short modular windows directly. [Differential class counts](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_math/hulls.json)

Define $e_a(y)=A_a(y)-y$ in signed ordinary integers. The two words differ only in the low $64-a$ bits, so $|e_a(y)|\le2^{64-a}-1$. Eliminating both round multipliers gives the necessary congruence
$$
 K_2^{-1}(x_H-x_L)-K_1G \equiv K_1d_1+d_2\pmod {2^{64}},
$$
where $|d_1|\le 2^{35}-2$ and $|d_2|\le 2^{38}-2$. The tempting test is whether a short lattice witness $(d_1,d_2)$ exists. **Every residue has one.**

Let $N=2^{64}$, $p=8{,}226{,}558{,}973$, $q=11{,}006{,}302{,}017$. They are coprime, $|qK_1-pN|=90{,}354{,}425$, and $0\le k<q$ is allowed for $d_1$. The $q$ points $kpN/q\bmod N$ form a uniform grid. Any target is within $N/(2q)$ of one of them, and its true orbit point $kK_1\bmod N$ differs by less than $|qK_1-pN|$. Thus the target is within 928,362,689 of an allowed orbit point, comfortably inside the permitted $d_2$ interval. The relaxation admits about 2,048 witness pairs per residue on average, and discards zero candidates. Enforcing actual bitwise correlations between the two error terms could yield a different test. [Certificate and scaled checks](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_math/interval.py) · [numerical bounds](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_math/interval.json)

There is a separate mismatch between binary row projections and modular arithmetic. An additive homomorphism from $\mathbb Z/2^{64}$ into an XOR vector space is determined by its value at 1 and factors through parity. Thus an arbitrary binary matrix has no general additive-homomorphism shortcut for the last multiplication. The covering certificate above is stronger for a specific proposed modular relaxation because it uses the actual multiplier.

## Generic search and structured observations

For a random black-box function on $N=2^{64}$ points, after $q$ distinct queries the unqueried target indicators are independent Bernoulli $1/N$. The most likely complete unqueried solution set is empty, with probability $(1-1/N)^{N-q}$. At $q=2^{55}$, even this best complete-set answer succeeds with probability about 0.368599. Exceeding 99.9% requires querying roughly 99.9% of the domain in this model. A birthday collision finds two inputs with the same unspecified output. A fixed target has a different success probability. Hellman/rainbow preprocessing changes online cost when amortized over targets. Its construction still consumes evaluations of that particular map. These are oracle-model observations. The public internal structure of $F$ is precisely where a full-rank improvement could still arise.

The sparse full-rank matrix $[I\mid J]$ has two nonzeros per row and defeats the symmetric low-prefix test until middle depth 60. Conversely, observing 32 independent bits from each separate output in 64 total independent equations gives $d=32$, within the target even after counting matrix lookups and the four multiplications per candidate.

I computed actual half-ranks for the linear xoroshiro128++ state transition. Observing one full state word after a single step gives two rank-64 halves for either word. At steps 1 through 12 the smallest projection exponent for this family was 60, for the high state word at step 6. Its two halves had ranks 60 and 63. A full state word at step zero has $d=0$. The output function `rotl(lo+hi,17)+lo` contains modular additions. An observed output word needs additional reasoning before it can be represented by binary linear rows. No concrete bounty matrix was supplied for testing. [State-transition source](https://prng.di.unimi.it/xoroshiro128plusplus.c) · [per-step ranks](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_math/hulls.json)

Each obstruction has a defined scope. The prefix argument bounds the depth before guaranteed affine pruning. The mixed differences bound direct list decomposition. The real-rank certificate bounds factorization of one Walsh kernel. The interval covering proof applies to the relaxation that keeps only the sizes of the two perturbations. A proof that all other algorithms need $2^{55}$ work would require substantially more.

## Reproduction

Run these commands from the experiment directory with Python 3, NumPy 2 and a C++20 compiler.

```sh
python math_probe.py exact 8 16 20
python math_probe.py full
python math_probe.py carry
python math_probe.py rectangle 16 24 32 64
python -c 'from math_probe import rectangle; print([rectangle(64,s) for s in (8,10,12,18,20,22)])'
python hulls.py
python inverse_probes.py
python bicliques.py
python interval.py
python rank_solve.py
g++ -O3 -march=native -std=c++20 lowbit.cpp -o lowbit
./lowbit 27
g++ -O3 -march=native -std=c++20 split_rank.cpp -o split_rank
./split_rank 14
g++ -O3 -march=native -std=c++20 degree.cpp -o degree
./degree 31
python diagram.py
```

The largest measured process used about 532 MiB RSS. No model or large table is required on disk. The experiment directory contains the source, JSON results and the diagram. [Main probe](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_math/math_probe.py) · [hull and state-rank probe](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_math/hulls.py) · [inverse probe](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_math/inverse_probes.py) · [interval proof](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_math/interval.py) · [exact solver](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_math/rank_solve.py) · [low-bit transform](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_math/lowbit.cpp) · [separation-rank computation](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_math/split_rank.cpp) · [diagram generator](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_math/diagram.py)

