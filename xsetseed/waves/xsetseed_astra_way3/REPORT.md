# Scalar carries, dense binary matrices and the width of a two-ended scan

A uniform invertible 64-by-64 binary matrix has probability **$1.4014002\times10^{-14}$** of admitting fewer than $2^{55}$ live states at a specified balanced midpoint of a paired-bit scan. Allowing the scan to choose any mixture of low and high bits gives **at most $4.624621\times10^{-13}$** probability that even one of its 33 possible midpoints meets that threshold. These are finite-dimensional results for the affine relation itself. They count states explicitly distinguished by a streaming recognizer. Converting that count to equivalent forward evaluations, or extending it to every inversion algorithm, requires a different argument.

The rotation observation in the brief is correct. At width 64, $x_H=\mathrm{rotl}(x_L,1)$ gives exactly two scalar residues. The unequal coefficients leave an uncancelled middle-word term. The number of residues supplies no bound on the cost per residue. This study has no full-width rotation seed-recovery timing, coupled unequal-scalar inverter, or arbitrary-matrix bounty solution. The C++ measurements below cover the supplied-word scalar carry predicate and an independent enumeration of the affine graph.

## 1. What changes when the two scalars differ

Use $N=2^n$ and arithmetic modulo $N$. Multiplication by an odd $K_2$ preserves a scalar relation for all integer coefficients, including zero and even coefficients, since $a(K_2w_H)-b(K_2w_L)=K_2(aw_H-bw_L)$. Write $A_j(y)=y\mathbin{\oplus}(y\gg j)$, $e_j(y)=A_j(y)-y$, and $\delta=y_H-y_L$. Then

$$
aA_j(y_H)-bA_j(y_L)
 =a\delta+(a-b)y_L+a e_j(y_H)-b e_j(y_L).
$$

The two middle-word terms cancel identically on the full word space exactly when $a=b\bmod N$. For a fixed $\delta$, the unrestricted term $(a-b)y_L$ takes $N/\gcd(N,a-b)$ values. In particular every value occurs for $a=1,b=2^r,\ r\ge1$. Restricting $y_L$ to a particular feasible differential class may narrow this set. Its size cannot be inferred from the scalar alone. Track 2's interval candidate count and its reported 0.15 seconds per unit-difference query therefore give no timing estimate for unequal scalars. [Track 2 report](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_track2/REPORT.md) · [coupled implementation](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_track2/coupled.cpp)

For supplied words $h,l$, there is an exact elementary carry predicate for $ah-bl=C\bmod N$. Start with $q_0=0$. At bit $i$, form $v=q_i+a h_i-b l_i-C_i$. Reject an odd $v$, otherwise set $q_{i+1}=v/2$. Accept on reaching the end, including a nonzero final carry. Inductively $2^i q_i=a(h\bmod 2^i)-b(l\bmod 2^i)-(C\bmod 2^i)$. This proves the parity test and the overflow convention. A signed 128-bit intermediate suffices for signed 64-bit coefficients. Every modular coefficient has a signed representative. More generally, if $2^k=\gcd(a,b,N)$, divisibility of $C$ by $2^k$ is necessary and sufficient to reduce the congruence by that common factor to a congruence modulo $2^{n-k}$. When both coefficients vanish modulo $N$, the relation reduces to $C=0\bmod N$.

Let $m=\min(0,a)+\min(0,-b)-1$ and $M=\max(0,a)+\max(0,-b)$. The carry remains in $[m,M]$ by induction. Thus $\lceil\log_2(|a|+|b|+2)\rceil$ bounds the number of **bits** sufficient to encode it. The number of candidate carry states can be linear in $|a|+|b|$. A conventional streaming representation of a shift by $r$ has an $r$-bit delay line. A small descriptor of one path does not bound the number of distinct paths or boundary labels.

For $0<r<n$, integer decomposition gives
$$
\mathrm{rotl}_n(x,r)=(2^r x\bmod N)+\lfloor x/2^{n-r}\rfloor.
$$
As $x$ ranges over all words, the correction takes each value in $[0,2^r-1]$ exactly $2^{n-r}$ times. Left premultiplication of a system of linear equations by an invertible matrix preserves its solution pairs, including this identity. An added affine offset inside one word is a different relation.

The C++ checker used every possible input word at $n=12,16,20$, then 65,536 deterministic pseudorandom inputs at each larger width. It checked each passing rotation relation and its rejected single-bit perturbation. Shifts were $1,2,17,n-1$ where in range. At each width it also checked 10,000 independent arbitrary signed coefficient pairs, single-bit perturbations, and edge values including both signed extremes and zero. At width 64, checking 65,536 positive/negative pairs took 16.0 ms for each of $r=1,2,17,63$, rounded to 0.1 ms. These times cover reading all bits of supplied pairs. [C++20 checker](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_way3/scalar.cpp) · [all timings](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_way3/scalar.jsonl)

| Width | Rotation-1 cases | Time for both outcomes per case |
|---:|---:|---:|
| 12 | 4,096 | 0.217 ms |
| 16 | 65,536 | 3.792 ms |
| 20 | 1,048,576 | 76.865 ms |
| 24 | 65,536 | 5.889 ms |
| 32 | 65,536 | 8.006 ms |
| 40 | 65,536 | 9.947 ms |
| 48 | 65,536 | 12.042 ms |
| 56 | 65,536 | 13.825 ms |
| 64 | 65,536 | 16.006 ms |

## 2. Linear structure of the published xoroshiro128++ transition

The reference uses $z=s_0\oplus s_1$, $s'_0=R_{49}s_0\oplus z\oplus(z\ll21)$, $s'_1=R_{28}z$. The rotation by 17 occurs in the nonlinear output function. A left shift by 17 in the state recurrence would describe a different generator. Cubiomes uses the same state transition. [Reference implementation](https://prng.di.unimi.it/xoroshiro128plusplus.c) · [Cubiomes source](https://github.com/Cubitect/cubiomes/blob/master/rng.h)

Using column vectors, the scan propagates all 128 coordinate basis vectors for 12 steps. It measures the two component words and their XOR. It also scans all 64 relative rotations in $s_0\oplus R_qs_1$ at every step. The two coordinate conventions are direct state input and input before the final per-word $F(x)=x\oplus(x\gg31)$, which changes the halves to $LF,HF$. A common invertible row premultiplier preserves $\operatorname{rank}(L\oplus HP_r)$. In contrast, $\operatorname{rank}(L\oplus P_r H)$ can depend on the row basis. Both orders are recorded separately. All 64 rotations and both directions of nonwrapping logical shift were evaluated for the three basic observations. [Scan and definitions](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_way3/matrices.py) · [all basic ranks, offsets and targets](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_way3/forward.json) · [relative-rotation scan](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_way3/rotated_observations.py) · [relative-rotation results](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_way3/rotated_observations.json)

Each cell lists the smaller half rank, the rank of $L\oplus H$, and the minimum rank of $L\oplus HR_r$ over all rotations. The table uses the folded input coordinates.

| Step | $s_0$ | $s_1$ | $s_0\oplus s_1$ |
|---:|---:|---:|---:|
| 1 | 64 / 64 / 61 | 64 / 0 / 0 | 62 / 64 / 62 |
| 2 | 63 / 64 / 61 | 62 / 64 / 62 | 63 / 62 / 62 |
| 3 | 63 / 63 / 62 | 63 / 62 / 62 | 63 / 63 / 61 |
| 4 | 63 / 64 / 62 | 63 / 63 / 61 | 63 / 63 / 62 |
| 5 | 63 / 64 / 62 | 63 / 63 / 62 | 60 / 63 / 62 |
| 6 | 63 / 63 / 62 | 60 / 63 / 62 | 63 / 60 / 60 |
| 7 | 62 / 63 / 62 | 63 / 60 / 60 | 62 / 63 / 61 |
| 8 | 63 / 62 / 62 | 62 / 63 / 61 | 63 / 63 / 61 |
| 9 | 63 / 63 / 62 | 63 / 63 / 61 | 63 / 64 / 62 |
| 10 | 62 / 63 / 61 | 63 / 64 / 62 | 63 / 64 / 61 |
| 11 | 62 / 63 / 62 | 63 / 64 / 61 | 63 / 64 / 61 |
| 12 | 64 / 62 / 61 | 63 / 64 / 61 | 62 / 63 / 61 |

The first-step $s_1$ exception follows directly from $s'_1=R_{28}(s_0\oplus s_1)$. For the other 35 basic observations, the tested rotation/shift ranks and half ranks are all at least 60 in both coordinate conventions. The extra $s_0\oplus R_qs_1$ family does yield lower values. At step one, $q=36$ cancels the unshifted $z$ term because $R_{36}R_{28}=I$. The right half in direct coordinates is the 21-bit left shift, of rank 43. The minimum half rank among all 64 relative rotations is also 43 at step two. Across steps 3–12, every half and both rotation-relative minima in this extended family have rank at least 60. Arbitrarily choosing general 64-by-128 observation maps would make “any linear combination” unrestricted, since each state transition is invertible.

A small achievable $\mathrm{wt}(\beta)$ alone is uninformative about the other masks in the same syndrome. For $n$ independent rows the set of $\beta=x_L\oplus x_H$ is an affine space of dimension $d=\operatorname{rank}(L\oplus H)$. Quotienting the equation $L\beta+(L+H)x_H=t$ by $\mathrm{im}(L+H)$ leaves $n-d$ independent equations. For uniformly sampled $t$, the expected number of masks of weight at most $k$ in that space is $2^{d-n}\sum_{j=0}^{k}\binom{n}{j}$. The basic scan reports the exact minimum weight for one recorded uniform pseudorandom target per observation. For the first-step $s_1$ case its unique mask has weight 31 in direct coordinates and 35 in folded coordinates. The remaining measured minima are zero or one in these targets, with at least $2^{60}$ masks feasible in each coset. These target measurements characterize the linear equations alone.

## 3. Exact boundary for an affine streaming recognizer

Consider $y=Bx+t$. A reader processes predetermined matching input/output coordinates in any order. Let $S$ contain the positions already read, $T=S^c$, $a=\operatorname{rank} B_{S,T}$ and $b=\operatorname{rank} B_{T,S}$. At this cut, the number of distinct nonempty continuation languages is exactly $2^{a+b}$. The number of extendible prefix strings is $2^{|S|+a}$. Each such string has $2^{|T|-a}$ completions. An implementation that explicitly retains a rejecting sink may add one state.

To prove this, use the parity-check matrix $A=[B\mid I]$. Past and future symbols contribute partial syndromes in subspaces $U=\mathrm{im}\,A_{\rm past}$ and $V=\mathrm{im}\,A_{\rm future}$. Their ranks are $|S|+b$ and $|T|+a$, and $U+V$ has rank $n$. The live past syndromes form $U\cap(t+V)$, of dimension $a+b$ after translation. Distinct live syndromes have disjoint possible futures. Equal syndromes have identical possible futures. This proves necessity and sufficiency for deterministic exact recognition. Each partial-syndrome fiber has $2^{2|S|-\dim U}$ strings, giving the prefix count. The future fiber follows by symmetry with its own dimension. The same subspace proof applies to any full-row-rank $[L\mid H]$ and any cut of individual bits, with width exponent $\operatorname{rank}A_{\rm past}+\operatorname{rank}A_{\rm future}-\operatorname{rank}A$.

For a sequence of ordered instances let $W_n$ be the maximum width exponent over cuts. The explicit minimal trellis has subexponential peak width exactly when $W_n=o(n)$. Traversing its reachable edges without enumerating complete paths has cost at most $2^{W_n}\operatorname{poly}(n)$ for a bounded-size symbol alphabet and polynomial-time linear algebra. Width $2^{n-O(1)}$ is within a constant factor of exhaustive width. Intermediate cases exist. For example, permute $k$ disjoint pairs straddling the midpoint, fixing all other coordinates. In ascending paired-bit order the midpoint has $a=b=k$, and no cut exceeds $2k$. Choosing $k\sim n/8$ gives exponent $n/4$. This gives an exact classification for the streaming representation. A compact linear basis can represent exponentially many states, and an algorithm with different information or access order need not visit them. A measured $2^{0.25 n}$ scaling would itself be exponential.

### Independent enumeration and finite-width scaling

One matrix at each width was sampled by rejecting singular uniform binary matrices. The matrix rows, all cut ranks for ascending and alternating-ends orders, and all midpoint splits are recorded. The independent C++ check explicitly enumerates all $2^n$ input words in Gray order through width 24 and counts distinct projected strings and live partial syndromes in separate bitmaps. Affine translation leaves all counts invariant. [Matrices and cut profiles](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_way3/dense.json) · [C++20 enumeration](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_way3/enumerate.cpp) · [verification driver](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_way3/midpoint.py) · [explicit counts and timings](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_way3/midpoint.json)

| Bits | Ascending midpoint states | Two-ended midpoint states | Two-ended live strings | Two-ended enumeration |
|---:|---:|---:|---:|---:|
| 12 | 4,096 | 1,024 | 2,048 | 0.010 ms |
| 16 | 16,384 | 32,768 | 65,536 | 0.159 ms |
| 20 | 262,144 | 262,144 | 1,048,576 | 2.211 ms |
| 24 | 4,194,304 | 4,194,304 | 4,194,304 | 42.316 ms |

| Bits | Ascending peak $\log_2$ states | Two-ended peak $\log_2$ states | Smallest midpoint $\log_2$ states over low/high splits |
|---:|---:|---:|---:|
| 12 | 12 | 10 | 10 |
| 16 | 14 | 15 | 14 |
| 20 | 18 | 18 | 17 |
| 24 | 22 | 22 | 21 |
| 32 | 32 | 29 | 29 |
| 40 | 38 | 39 | 37 |
| 48 | 46 | 46 | 44 |
| 56 | 55 | 54 | 54 |
| 64 | 62 | 63 | 61 |

The least-squares slopes of $\log_2$ two-ended midpoint state count, live prefix count and enumeration time over 12–24 bits are 0.975, 0.925 and 0.995 per added bit. Over all nine widths the peak-width exponents have slopes 0.989 for ascending order and 1.007 for alternating ends. These slopes describe one matrix per width. The rank computation for all listed cut profiles took 5.58 ms at 64 bits. Its computed $2^{63}$ two-ended states would require 1 EiB even at one bit per state. Computing their number uses only the rank information.

### Exact probability law at the midpoint

Write $J(n,k)=\prod_{i=0}^{k-1}(2^n-2^i)$ for the number of injections of an ordered $k$-basis, and ${n\brack k}=J(n,k)/J(k,k)$ for the binary Gaussian binomial. A random invertible map has uniform images for each ordered independent tuple.

Reveal $k$ input coordinates and $h$ output coordinates. Let $D_1,D_2$ be the dimensions of the two directional kernels, meaning past input vectors that map into seen outputs, and future input vectors that map into unseen outputs. Counting pairs of subspaces of test dimensions $i,j$ gives
$$
\mathbb E\left[{D_1\brack i}{D_2\brack j}\right]
={k\brack i}{n-k\brack j}\frac{J(h,i)J(n-h,j)}{J(n,i+j)}.
$$
The two source spaces and the two allowed image spaces are disjoint within each pair, so the numerator counts independent image choices. This triangular array uniquely determines the joint mass by two backwards Gaussian-binomial substitutions. At any midpoint with $k+h=n$, the state exponent is $n-D_1-D_2$. All probabilities reported here use integer counts divided by $|\mathrm{GL}_n|=J(n,n)$. The implementation agrees with a full enumeration of $\mathrm{GL}_4$ for the balanced split and every split of the eight individual coordinates by input/output count at its midpoint. [Exact integer recurrences](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_way3/laws.py) · [full distribution and bounds](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_way3/laws.json)

At $n=64,k=h=32$, the probabilities for total deficiency 0, 1, 2, 3 and 4 are 0.083399, 0.333594, 0.407726, 0.151290 and 0.022552. The probability of width at most $2^{55}$ is $9.553194\times10^{-12}$, and the probability of strictly smaller width is $1.401400\times10^{-14}$. A two-ended scan, even one that adaptively chooses its next end using the matrix, must cross one of 33 low/high midpoints. A union bound gives $3.152554\times10^{-10}$ for the non-strict threshold and $4.624621\times10^{-13}$ for the strict one. The bound allows dependence among the 33 events. [Exact midpoint probability chart](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_way3/midpoint_law.html)

Even arbitrary coordinate orderings have an asymptotic obstruction for this representation. Under independent uniform matrix entries, the two crossing blocks at the midpoint after $n$ individual symbols have square sizes $k,n-k$ and disjoint entries. For an $m$-square block, the probability of deficiency $d$ is ${m\brack d}J(m,m-d)/2^{m^2}\le C\,2^{-d^2}$ for an absolute $C$, by the product formula. Conditioning the entire matrix on invertibility increases probabilities by at most $1/\prod_{i=1}^n(1-2^{-i})<3.47$. The sum-deficiency tail is thus at most $O((d+1)2^{-d^2/2})$. There are $\binom{2n}{n}\le2^{2n}$ choices of the midpoint symbols. With probability tending to one, **every single-bit order** therefore has width at least $2^{n-O(\sqrt n)}$. At width 64 a union bound using the exact joint laws over all midpoint choices bounds the chance of any ordering reaching at most $2^{47}$ midpoint states by $1.353\times10^{-5}$. That all-order bound is inconclusive at $2^{55}$.

## 4. Distance from a uniform invertible matrix to structured families

Distances below use the original bit coordinates. Matrix Hamming distance counts differing entries. Rank distance is the rank of the XOR. In the triangular and banded families the entries on the allowed support are free, including the diagonal. Requiring an invertible lower-triangular approximant fixes its diagonal to ones and changes the question. For a nonlinear scalar map a separate function-distance definition is needed.

### Fixed rotation, shift, and the closest of several rotations

Let a fixed map $Q$ have rank $q$, and let $D=\dim\ker(B-Q)$. A $k$-space can satisfy $B|_U=Q|_U$ only when it misses $\ker Q$. Such spaces number $2^{(n-q)k}{q\brack k}$, by choosing a projected subspace and a graph into the kernel. Each has probability $1/J(n,k)$ of agreement. Hence
$$
m_k=\mathbb E{D\brack k}=2^{(n-q)k}{q\brack k}/J(n,k),\qquad
p_d=m_d-\sum_{e>d}{e\brack d}p_e .
$$
The exact rank-distance law is $\Pr[\mathrm{dist}=n-d]=p_d$. It applies to a nonwrapping shift by $r$ with $q=n-r$, and to every rotation with $q=n$. At $n=64$, a fixed rotation has nullity 0, 1, 2 or 3 with probabilities 0.288788, 0.577576, 0.128350 and 0.005239. The chance that **any** of the 64 rotations has rank distance at most 54 is at most $1.745\times10^{-28}$. The sample's closest rank distance was 62 at rotation 9, and its closest matrix Hamming distance was 2,023 at rotation 18. Among the 127 signed logical shifts, including zero, the closest rank distance was 62 and the closest Hamming distance was 2,027.

For an exact joint law over $Q_1,\ldots,Q_s$, the mixed Gaussian moments sum over tuples of subspaces $U_j$ of the prescribed dimensions. On $U=\sum U_j$, the assignments $B|_{U_j}=Q_j|_{U_j}$ must define a consistent injective linear map. A compatible tuple contributes $1/J(n,\dim U)$, every other tuple contributes zero. Invert the triangular moment transforms in each coordinate. The distribution of the closest rank distance is the distribution of $n-\max_j D_j$. This is an exact finite formula. Evaluating its 64-rotation joint law by that expansion is expensive. The numerical probability above uses the single-rotation law and a union bound.

### Lower triangular matrices and the effect of permutations

The exact minimum rank $d_\triangle(B)$ has a short formula. Write $B_{<i,>i}$ for earlier rows restricted to columns strictly above row $i$'s diagonal. Then
$$
d_\triangle(B)=\sum_{i=0}^{n-1}\big(\operatorname{rank} B_{\le i,>i}
                                  -\operatorname{rank} B_{<i,>i}\big).
$$
In a completion of the strict upper triangle of $B$, a row whose fixed suffix is independent of the prior restricted rows must increase rank. Otherwise fill its free prefix from a linear combination of the prior completed rows with that suffix. This realizes all the forced increments simultaneously. Hamming distance is the number of ones strictly above the diagonal.

There is also an efficient **exact distribution** under uniform $\mathrm{GL}_n$. After $i$ rows, keep their projected rank $r$ on columns $i,\ldots,n-1$ and the accumulated distance. Conditional on those two statistics, the projected space is uniform among $r$-spaces by invertible changes on the remaining columns. Forgetting column $i$ reduces its dimension by one with probability $(2^r-1)/(2^{n-i}-1)$, the probability that the axis lies in this subspace. Call the resulting rank $u$. Among the $2^n-2^i$ choices of the next independent row, precisely $2^{i+1+u}-2^i$ keep rank $u$. The others increase both rank and distance by one. Initialize with both statistics zero. This recurrence counted exactly $|\mathrm{GL}_{64}|$ matrices. All counts for $\mathrm{GL}_4$ matched direct enumeration. The row-completion formula also matched minimization over every triangular correction on $\mathrm{GL}_3$. [Implementation and exhaustive checks](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_way3/laws.py) · [exact distribution in integer counts](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_way3/laws.json)

At width 64, the mean nearest triangular rank distance is **31.753668**. Distances 30, 31, 32 and 33 have probabilities 0.009518, 0.304575, 0.609150 and 0.076144. The measured matrix has distance 31 in rank and 1,018 in Hamming distance. For any fixed set of $m$ forbidden entries, the exact expected Hamming distance is $m2^{n-1}/(2^n-1)$, since each row of a uniform invertible matrix is uniform nonzero.

An LU or Bruhat factorization performs general binary row or column operations. Carry significance attaches to individual coordinate positions, so factoring a matrix does not preserve a coordinate-level locality conclusion. Permuting rows and columns alone can expose a genuine corner. A seeded search produced a 14-by-14 unit lower-triangular corner and an 8-by-8 identity corner in the sample, with every constrained entry checked. The data include the row and column witnesses. They are lower bounds on the largest possible corners. To upper-bound larger ones, an adaptive choice of $k$ rows and $k$ columns can expose a zero square with probability at most $\binom nk^2 2^{-k^2}/\Pr(\mathrm{GL})$. A permuted identity square has the additional $k!$ factor. A unit-lower corner of order $2k$ contains a zero square of order $k$. Thus a 20-by-20 unit-lower corner has probability at most $6.268\times10^{-8}$, even allowing all row and column permutations. An 11-by-11 identity corner has probability at most $2.875\times10^{-5}$. [Witness coordinates](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_way3/dense.json) · [probability bounds](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_way3/laws.json)

### Banded matrices and general Hamming laws

For a mask $F_i=\{j:|i-j|>w\}$ on every row, Hamming distance to the band is exactly $\sum_i\mathrm{wt}(B_i|_{F_i})$. The same formula with $F_i=\{j:j>i\}$ gives the triangular Hamming distance. The following table gives exact Hamming distances and verified rank intervals for the sampled 64-by-64 matrix. The lower bound completes each of the two one-sided staircases separately. The upper bound greedily extends a row space while enforcing all prescribed entries. The last column is a lower bound for a fresh uniform $B$, holding with at least 99% probability.

| Half bandwidth | Sample Hamming distance | Sample rank interval | Random-matrix 99% rank floor |
|---:|---:|---:|---:|
| 0 | 2,015 | 32–61 | 56 |
| 1 | 1,945 | 31–61 | 50 |
| 2 | 1,882 | 31–59 | 46 |
| 4 | 1,747 | 31–56 | 41 |
| 8 | 1,517 | 27–50 | 32 |
| 16 | 1,123 | 24–40 | 21 |

For the probability column there are $2^{f}$ band choices, $f=n(2w+1)-w(w+1)$. With independent entries, each fixed correction has the ordinary square-matrix nullity law given above. Union bound over the band choices and divide by $\Pr(\mathrm{GL})$. The lower bound in this column need not hold for a specified individual matrix. [Sample and intervals](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_way3/dense.json)

Here are exact finite laws for the band rank and Hamming distances, including conditioning on invertibility. Put $V=\mathbb F_2^n$ and $\mu(W,V)=(-1)^d2^{d(d-1)/2}$ with $d=\operatorname{codim}W$. This Möbius coefficient follows by the Gaussian binomial identity $\sum_{j=0}^{d}{d\brack j}(-1)^j2^{\binom j2}=\prod_{i=0}^{d-1}(1-2^i)$, which vanishes for $d>0$. Thus $\sum_{W\supseteq\mathrm{span}(\rm rows)}\mu(W,V)$ selects exactly the full-rank row tuples.

* For **Hamming distance**, the probability generating polynomial is
$$
\frac1{|\mathrm{GL}_n|}\sum_{W\le V}\mu(W,V)
       \prod_i\left(\sum_{v\in W}z^{\mathrm{wt}(v|_{F_i})}\right).
$$
  A prescribed row pattern is incorporated by XOR before restriction. For the closest member of a finite list $Q_j$, replace the row monomial by $\prod_j z_j^{\mathrm{wt}(v\oplus(Q_j)_i)}$ and sum the joint coefficients by their smallest exponent. This yields the exact minimum Hamming-distance law for all rotations or shifts, whose distances are dependent.
* For **rank distance**, write $\pi_i$ for projection onto $F_i$. A rank-at-most-$r$ completion exists exactly when some $r$-dimensional row space $U$ satisfies $\pi_i B_i\in\pi_i U$ for every row. For each nonempty subcollection $\mathcal J$ of $r$-spaces, put $E_i=\bigcap_{U\in\mathcal J}\pi_i U$. Its inclusion-exclusion contribution to the CDF numerator is
$$
(-1)^{|\mathcal J|-1}\sum_{W\le V}\mu(W,V)
       \prod_i |\{v\in W:\pi_i v\in E_i\}|.
$$
  Sum over the subcollections and divide by $|\mathrm{GL}_n|$. Successive CDF differences give the PMF. This exact formula can be far more expensive than computing the one-sided triangular recurrence. At width 3 the minimum rank distances to the diagonal family are 0, 1 and 2 for exactly 1, 48 and 119 of the 168 invertible matrices. Both this formula and the multivariate Hamming formula matched exhaustive enumeration. The full 64-bit band PMFs were not evaluated. [Independent finite checks](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_way3/finite_laws.py)

### Modular scalar maps

Matrix rank distance to $x\mapsto cx\bmod 2^n$ presupposes binary linearity. The map is $\mathbb F_2$-linear **exactly when $c\bmod 2^{n-1}$ has at most one set bit**. If $c$ has two occupied positions $i<j<n-1$, the distinct basis images $c$ and $2^{j-i}c$ overlap below the top bit. Their XOR differs from their modular sum since $(u+v)-(u\oplus v)=2(u\mathbin{\&}v)$. Conversely shifts of a coefficient with at most one sub-top bit can overlap only at the discarded carry out of the top position. Thus every combination of basis images adds linearly. For $n\ge3$ the only invertible linear scalar maps have $c=1$ or $1+2^{n-1}$. Both of these odd linear scalars were at rank distance 64 from the sampled matrix. Matching columns at the basis inputs of a nonlinear scalar defines a linear surrogate and can miss interactions on other inputs.

For any $c$, a meaningful alternative is **word disagreement on the truth table**. Let $A_c=|\{x:Bx=cx\bmod N\}|$. For each $k$-element subset $S$ of words of binary rank $r$, the prescribed graph $x\mapsto cx\bmod N$ extends to an injective map on $\mathrm{span}(S)$ precisely if the image vectors and the paired graph vectors both have rank $r$. Consequently $\mathbb E\binom{A_c}k$ sums $1/J(n,r)$ over those compatible subsets. Ordinary binomial inversion yields the exact probability law of $N-A_c$. For the closest of multiple scalars use mixed binomial moments and the same combined-graph consistency test. In particular $\mathbb E A_c=1+(N-\gcd(c,N))/(N-1)$, equal to 2 for odd $c$. At $n=3,c=3$, exhaustive enumeration found agreement counts 1, 2, 3, 4 and 6 for respectively 60, 63, 36, 6 and 3 matrices, exactly matching the formula. Full-width truth-table laws for the minimum over all scalars were not numerically expanded. [Finite scalar check](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_way3/finite_laws.py)

## Reproduction and scope

Run the following from this directory with Python 3 and a C++20 compiler. The native programs use the GCC/Clang signed 128-bit integer extension for the signed-coefficient check. All listed calculations ran on one Ryzen 7 7800X3D CPU thread per process. Peak measured RSS for each separate run was under 17 MiB. The largest explicit graph enumeration was $2^{24}$ words. Full-width affine counts and probabilities use rank formulas and integer recurrences.

```sh
g++ -O3 -march=native -std=c++20 scalar.cpp -o scalar
./scalar > scalar.jsonl
g++ -O3 -march=native -std=c++20 enumerate.cpp -o enumerate
python3 matrices.py dense
python3 matrices.py forward
python3 rotated_observations.py
python3 midpoint.py
python3 laws.py
python3 finite_laws.py
python3 chart.py
```

The observed affine state counts describe the width of recognizing the matrix graph. The surviving classes of a join with the seed generator, the cost of unequal-scalar inversion, and the best general-purpose inversion complexity are unresolved here. In particular there is no demonstrated sub-$2^{55}$ equivalent-work result for an arbitrary dense observation or universal lower bound at that threshold.
