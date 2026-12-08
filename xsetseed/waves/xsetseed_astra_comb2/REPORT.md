# Two-round xSetSeed reversal with native XOR-CDCL and coupled carry propagation

**Verdict.** No tested solver demonstrated the $2^{55}$ GPU-seed-equivalent target. On the same two independent full-rank matrix trials at each completed width from 12 through 22, CryptoMiniSat's fitted conflict exponent was **0.96655** and its fitted wall-time exponent was **1.20791**. At the 22-bit median of **450.74 seconds**, reaching $2^{55}$ at 64 bits would require a subsequent wall-time exponent at most **0.1768** under the supplied 465-billion-seeds/s calibration. Beating the full $2^{64}$ GPU scan allows **0.3911**. These thresholds quantify the improvement a full-width implementation would need.

At 24 bits, **0/3** unrestricted CryptoMiniSat matrix trials and **0/2** unrestricted CaDiCaL trials reached terminal UNSAT. Carry-guided positive-cover runs completed through 28 bits after explicit word enumeration. The tables give each solver cap and scope.

A 64-bit test identifies the obstruction more directly. With two free seed bits, a perfect propagator for individual output bits left a full-rank unknown-column system on every one of 3,072 sampled cubes. With seven free bits, even the exact affine hull of the syndromes had rank 64 on every sampled cube. Ordinary Gaussian elimination cannot reject any target on a full-rank projected cube using that information alone.

![Paired wall-time and conflict scaling](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb2/scaling.png)

## Exact model and verification

All arithmetic is modulo $2^n$. The two inputs are $u$ and $u+G$. Each branch computes $v=A_a(u)$, $y=K_1v$, $w=A_b(y)$, $x=K_2w$, where $A_s(q)=q\oplus(q\gg s)$. The common output constraint is $M'_Lx_L\oplus M'_Hx_H=t$. The final xorshift has already been folded into the supplied linear map. We used $a=\lfloor(30n+32)/64\rfloor$, $b=\lfloor(27n+32)/64\rfloor$, and the low $n$ bits of the actual constants at every width. $G=$ `9e3779b97f4a7c15`, $K_1=$ `bf58476d1ce4e5b9`, $K_2=$ `94d049bb133111eb` in hexadecimal.

Trial 0 reproduces Way 2's matrix generator, conditioned on invertibility of both halves. Trials 1 and 2 draw a uniform binary $n$ by $2n$ matrix conditional only on total row rank $n$. Each ordinary target comes from a planted seed. The separate uniform-target control maps a uniform independent $2n$-bit string through the full-rank matrix, making the RHS uniform even for unattainable targets. Three full scalar scans at every even width 12–28 supply independent truth sets, including 28-bit comparisons in the audit. The 64-bit reference runs scan $2^{24}$-seed slices. At full arithmetic width a separate 32-run set checks planted and independent 4- and 6-free-bit cubes, including trial 2 with both matrix halves singular. 29 of those runs finished, all agreeing with direct enumeration. [64-bit backend checks](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb2/checked64.jsonl) Every reported model was checked by direct integer arithmetic. Complete runs block each distinct seed and continue to UNSAT. The benchmark rejects answer-set discrepancies on its in-process checks and on the independent grid audit. [Exact circuit and instances](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb2/experiment.py) · [Independent C++ oracle](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb2/oracle.cpp) · [Truth sets and half-ranks](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb2/reference.jsonl)

All solver runs use one thread on a Ryzen 7 7800X3D. Configurations and trials ran concurrently with other research. The CSV separates solve wall time, CPU time and Python formula construction. C++ input parsing and API insertion precede the solve timer. Exact counters are cumulative through terminal UNSAT or the stated cap. A capped job is a lower bound on that particular run's work. CaDiCaL 1.9.5 uses a 2,500-conflict-budget loop to check the CPU deadline. CryptoMiniSat 5.18.1 uses its native CPU limit. The interpretation of these counters and times depends on the hardware and solver. [Every exact counter, model, cap and time](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb2/measurements.csv) · [Independent result audit](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb2/audit.py) · [Audit totals](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb2/audit.json)

## Complete root enumeration and scaling

The table uses the longest measurement or a completion for each matrix. “Cap” records a censored run. The displayed fits use trials 1 and 2 together only at widths where both completed. The three-trial panel is reported separately to show sensitivity to the matrix ensemble.

| Bits | Trial | End | Models | Conflicts | Decisions | Propagations | Wall s | CPU s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 12 | 0 | UNSAT | 2 | 6,026 | 8,227 | 756,122 | 0.113 | 0.113 |
| 12 | 1 | UNSAT | 2 | 5,568 | 6,257 | 698,956 | 0.101 | 0.100 |
| 12 | 2 | UNSAT | 2 | 4,227 | 5,155 | 454,424 | 0.072 | 0.072 |
| 14 | 0 | UNSAT | 3 | 21,580 | 25,110 | 3,295,827 | 0.484 | 0.477 |
| 14 | 1 | UNSAT | 1 | 15,094 | 18,576 | 2,303,844 | 0.314 | 0.313 |
| 14 | 2 | UNSAT | 2 | 17,768 | 21,006 | 2,529,861 | 0.381 | 0.375 |
| 16 | 0 | UNSAT | 3 | 54,542 | 70,044 | 10,528,395 | 1.676 | 1.670 |
| 16 | 1 | UNSAT | 2 | 54,466 | 67,377 | 11,331,320 | 1.679 | 1.654 |
| 16 | 2 | UNSAT | 2 | 82,797 | 101,192 | 15,994,985 | 2.271 | 2.262 |
| 18 | 0 | UNSAT | 1 | 346,597 | 451,793 | 107,322,938 | 16.109 | 16.007 |
| 18 | 1 | UNSAT | 3 | 90,505 | 109,597 | 25,401,750 | 3.430 | 3.410 |
| 18 | 2 | UNSAT | 1 | 89,902 | 104,976 | 25,181,878 | 3.592 | 3.578 |
| 20 | 0 | UNSAT | 2 | 1,465,912 | 2,125,456 | 534,545,612 | 92.855 | 92.450 |
| 20 | 1 | UNSAT | 1 | 925,737 | 1,257,250 | 287,399,043 | 45.098 | 44.951 |
| 20 | 2 | UNSAT | 3 | 1,427,685 | 2,143,928 | 316,046,168 | 65.861 | 65.247 |
| 22 | 0 | UNSAT | 1 | 7,869,431 | 13,684,720 | 3,223,791,958 | 1,085.375 | 1,051.686 |
| 22 | 1 | UNSAT | 2 | 6,093,651 | 10,180,879 | 1,866,509,357 | 684.005 | 644.032 |
| 22 | 2 | UNSAT | 1 | 2,373,112 | 3,917,481 | 782,933,715 | 217.469 | 207.771 |
| 24 | 0 | cap | 0 | 1,118,682 | 1,623,073 | 527,262,847 | 136.052 | 130.453 |
| 24 | 1 | cap | 0 | 1,267,549 | 1,998,910 | 464,922,381 | 135.940 | 130.227 |
| 24 | 2 | cap | 0 | 1,101,788 | 1,621,122 | 438,124,324 | 136.489 | 131.511 |

| Widths | Conflicts | Decisions | Propagations | Wall time | CPU time |
| --- | --- | --- | --- | --- | --- |
| OLS 12–22 | 0.96655 | 1.01396 | 1.10869 | 1.20791 | 1.20259 |
| 12–16 | 0.95219 | 0.97118 | 1.14159 | 1.12967 | 1.12750 |
| 16–20 | 1.02494 | 1.08366 | 1.11622 | 1.20299 | 1.20363 |
| 20–22 | 0.92353 | 1.02571 | 1.06720 | 1.51113 | 1.47521 |

With a censored 24-bit endpoint the recorded runs give a 20–24 lower bound of 0.00243 for the paired conflict slope and 0.32396 for the time slope. Even using the observed 24-bit time lower bound as an anchor, reaching the supplied-rate budget permits a subsequent time slope no greater than 0.2288.

| Trial | 24-bit status | 20→24 conflict slope | 20→24 wall slope | Models found / independent truth |
| --- | --- | --- | --- | --- |
| 1 | capped | ≥0.11334 | ≥0.39796 | 0/2 |
| 2 | capped | ≥-0.09346 | ≥0.26282 | 0/1 |

With all three trials together through 22, conflict/time OLS is **1.00279 / 1.24367**. Individual paired-panel endpoint slopes are 1.0096, 0.9133 for conflicts. All slopes use base-2 logarithms, medians taken before logging and an unweighted fit. Two or three matrices per width cannot identify an asymptotic exponent. The original one-round solver reported 0.70488 / 0.77470 through 24 bits on a different instance family. The next subsection controls for the matrix and the planted target. [Prior one-round report](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_way1/REPORT.md) · [Root results](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb2/baseline.jsonl) · [Extended runs](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb2/extended.jsonl)

### Matched one-round control

For each full instance, I computed the planted intermediate difference $Q=y_H-y_L$ and supplied it to the one-round solver. The matrix, RHS, target encoding, solver, and planted trajectory remain identical. The one-round solver enumerates arbitrary $y_L$ with $y_H=y_L+Q$ and therefore has a different set of candidate solutions. Every one-round result was verified against its own direct arithmetic scan. This controls for the matrix ensemble and measures the value of being given the intermediate difference. On the same jointly completed widths its conflict/time slopes were **0.72943 / 0.77105**. [Matched control](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb2/one_round.py) · [Exact one-round counters](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb2/matched_one.jsonl)

| Bits | Paired one-round conflicts | Paired full conflicts | One-round wall s | Full wall s | Full / one-round time |
| --- | --- | --- | --- | --- | --- |
| 12 | 1,297 | 4,898 | 0.024 | 0.086 | 3.57× |
| 14 | 5,042 | 16,431 | 0.071 | 0.347 | 4.89× |
| 16 | 13,078 | 68,632 | 0.202 | 1.975 | 9.80× |
| 18 | 26,714 | 90,204 | 0.449 | 3.511 | 7.82× |
| 20 | 87,460 | 1,176,711 | 1.700 | 55.480 | 32.63× |
| 22 | 240,692 | 4,233,382 | 5.441 | 450.737 | 82.84× |

The matched one-round control also completed both 24- and 26-bit trials. Its 12–24 slopes were **0.73813 / 0.80508** for conflicts and time. Its 24–26 endpoint slopes were **0.73055 / 0.93030**. Both 28-bit trials reached their 200 CPU-second caps.

### CaDiCaL 1.9.5 on the same forward RREF circuit

| Bits | Trial | End | Models | Conflicts | Decisions | Propagations | Wall s | CPU s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 12 | 0 | UNSAT | 2 | 6,956 | 8,548 | 1,605,114 | 0.183 | 0.182 |
| 12 | 1 | UNSAT | 2 | 6,451 | 6,783 | 1,402,505 | 0.144 | 0.144 |
| 14 | 0 | UNSAT | 3 | 20,542 | 22,043 | 3,671,293 | 0.531 | 0.529 |
| 14 | 1 | UNSAT | 1 | 16,931 | 18,987 | 3,304,399 | 0.402 | 0.400 |
| 16 | 0 | UNSAT | 3 | 72,929 | 82,667 | 15,286,840 | 2.762 | 2.752 |
| 16 | 1 | UNSAT | 2 | 48,158 | 49,507 | 13,935,381 | 1.690 | 1.685 |
| 18 | 0 | UNSAT | 1 | 423,419 | 456,955 | 131,202,458 | 25.931 | 25.779 |
| 18 | 1 | UNSAT | 3 | 124,975 | 136,994 | 33,617,599 | 5.424 | 5.336 |
| 20 | 0 | UNSAT | 2 | 1,861,010 | 2,101,690 | 621,893,762 | 232.292 | 225.838 |
| 20 | 1 | UNSAT | 1 | 968,393 | 1,071,560 | 314,307,227 | 88.501 | 85.491 |
| 20 | 2 | UNSAT | 3 | 939,930 | 1,018,070 | 336,463,306 | 73.104 | 72.256 |
| 22 | 0 | cap | 0 | 422,601 | 481,949 | 185,761,105 | 48.645 | 45.287 |
| 22 | 1 | UNSAT | 2 | 4,192,849 | 4,621,798 | 1,713,820,933 | 602.453 | 548.327 |
| 22 | 2 | UNSAT | 1 | 2,250,925 | 2,516,506 | 863,017,153 | 328.234 | 272.730 |
| 24 | 0 | cap | 0 | 340,086 | 401,139 | 180,014,789 | 45.889 | 45.374 |
| 24 | 1 | cap | 1 | 15,277,267 | 17,083,685 | 7,201,280,797 | 2,218.410 | 2,200.026 |

## Encodings, online elimination and branching

Each shift uses native XOR equations. Constant multiplication places shifted input words in bit columns and compresses groups with full/half adders. A sum is a native parity and each carry is the majority of its inputs. Final overflows are discarded. CaDiCaL receives an equisatisfiable CNF decomposition of each XOR. The inverse-redundant variant adds all four backward products, two per branch. The separate orientation experiments keep exactly one product relation per stage and use inverse right-shift XORs where required. “Backward” starts at both output words, “center” starts at both $y$ words, and “meet” constrains forward round one against inverse round two.

For sparse bases we apply randomized information-set permutations and retain low-weight independent row combinations with the correct transformed RHS. Trial 0 at 64 bits imports the original Way 2 certified weight-15–18 basis. Exhaustive enumeration of the entire row space at widths 12–28 certified that the weight multiset of our sampled basis matched a minimum-total-weight basis for both trials at every tested width. The exact check needs only one independent basis per weight bucket. All three observation encodings represent the same affine constraint. In an isolated exact Gaussian propagator, consistency and forced coordinates depend only on the restricted row space and RHS, so the three bases imply exactly the same bits. A solver can still change its ordering, learned clauses and propagation cost. [ISD and RHS generation](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb2/experiment.py) · [Toy certificates](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb2/basis_certificate.json) · [Certificate generator](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb2/light.cpp) · [Original 64-bit basis](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_way2/light_basis64.json)

Cells are **median conflicts / median wall seconds** across trials 0 and 1 when both completed. “1/2 complete” and “0/2 complete” are censored endpoints. A dash marks an unmeasured configuration. All decision and propagation counts are in the CSV. “Gaussian” explicitly enables online elimination, sets the minimum matrix size to two rows and disables automatic shutdown. At 64 bits the verbose run actually initialized the 4,295 by 8,257 forward matrix. A full-width augmented diagnostic initialized a 6,573 by 12,424 matrix. The no-GJ control logged zero selected matrices. [Native runner](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb2/cms.cpp) · [64-bit matrix log](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb2/verbose_64_0_rref_base.log) · [No-GJ control log](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb2/nogauss.log)

At width 18, adding the differential constraints multiplied median conflicts by **1.19** and median wall time by **1.69** relative to matched Gaussian RREF runs. Auxiliary clauses changed branching and per-conflict costs. The relative performance of lighter rows varied across paired widths.

| Configuration | 12 | 14 | 16 | 18 | 20 | 22 | 24 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CMS Gaussian RREF | 5,797 / 0.107 | 18,337 / 0.419 | 54,504 / 1.671 | 218,551 / 9.807 | 1,195,824 / 100.882 | — | — |
| CMS Gaussian light basis | 7,150 / 0.130 | 18,010 / 0.378 | 54,204 / 1.558 | 219,634 / 9.508 | 1,218,648 / 107.622 | 0/2 complete | 0/2 complete |
| CMS Gaussian RREF + light | 6,230 / 0.115 | 17,684 / 0.400 | 50,852 / 1.628 | 222,272 / 10.072 | 1,186,783 / 110.740 | 0/2 complete | 0/2 complete |
| CMS differential carries | 6,592 / 0.169 | 22,886 / 0.884 | 84,012 / 3.951 | 259,116 / 16.532 | 1,333,409 / 169.672 | 0/2 complete | 0/2 complete |
| CMS inverse redundant | 5,022 / 0.132 | 15,272 / 0.509 | 45,012 / 1.995 | 207,173 / 10.893 | 1,300,955 / 103.149 | — | — |
| CMS both differential intervals | 6,548 / 0.255 | 25,082 / 1.422 | 87,218 / 6.628 | 368,297 / 30.106 | 1,245,061 / 105.365 | 0/2 complete | 0/2 complete |
| CaDiCaL CNF RREF | 6,704 / 0.164 | 18,736 / 0.466 | 60,544 / 2.226 | 274,197 / 15.678 | 1,414,702 / 160.396 | 1/2 complete | 0/2 complete |
| CMS native XOR, GJ disabled | 6,802 / 0.275 | 19,884 / 0.973 | 73,954 / 4.305 | 290,864 / 29.893 | 0/2 complete | — | — |
| CMS Gaussian original dense rows | 6,350 / 0.254 | 17,093 / 0.605 | 61,677 / 2.581 | 220,236 / 15.586 | 1,155,059 / 99.737 | — | — |

| Configuration | 12 | 14 | 16 | 18 | 20 | 22 | 24 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| backward | 3,624 / 0.129 | 13,994 / 0.563 | 39,414 / 1.131 | 303,386 / 10.626 | 1,748,770 / 107.904 | — | — |
| center | 3,540 / 0.151 | 13,997 / 0.684 | 37,701 / 1.347 | 207,320 / 10.888 | 1,612,641 / 96.505 | — | — |
| meet | 5,153 / 0.224 | 16,176 / 0.753 | 76,408 / 3.113 | 208,030 / 11.412 | 1/2 complete | — | — |

### Exact differential constraints

The augmented circuit introduces $D=v_H-v_L$, $Q=y_H-y_L=K_1D$, $R=w_H-w_L$, and $x_H-x_L=K_2R$. It imposes the cyclic interval $G-2(2^{n-a}-1)\le D\le G+2(2^{n-a}-1)$ using forbidden binary prefixes. For a shift with offset $o$ and translated offset $d$, let $c_o,c_d$ be the incoming carries of the two additions. Then $o\oplus c_o$ is the branch XOR before the shift and $d\oplus c_d=A_s(o\oplus c_o)$ after it. Explicit parity equations couple adjacent lanes, and the two majority transitions compute their outgoing carries. Round one uses $(o,d)=(G,D)$ and round two uses $(Q,R)$. The second-interval variant also introduces $E=R-Q$ and explicitly restricts its cyclic distance from zero to $2(2^{n-b}-1)$. This factorization shares the actual branch variables.

The C++ external propagator visits columns $j,j+s,j+2s$ together. Its at-most-64 carry states track the input-addition and shifted-addition carries across the at-most-three lanes. Origin labels tie the carries at the far end to the next lane's initial carries. Forward/backward reachability keeps exactly the values supported in each of eight partially assigned words, including either offset. A second eliminator restricts the public observation rows to the currently unresolved coordinates. New literals and conflicts become clauses guarded by the current assumption prefix. CMS performs unrestricted CDCL and online elimination inside each residual cube. The interface operates at external branching nodes. Residual cubes use CMS’s internal decision policy. The direct IPASIR-UP implementation in the next subsection operates inside CDCL. The matched lookahead-only CMS control uses the same split rule and solver simplification settings. [Automaton](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb2/automaton.h) · [C++20 solver](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb2/native.cpp)

The automaton matched exhaustive feasibility and **all** forced coordinate values on 1,000 partial-assignment cases with fixed and variable offsets, including 156 impossible cases and 28,156 newly forced literals. The main dynamic suite produced **1,389** external carry units, **0** extra observation units and **0** external conflicts across its recorded trials. Lookahead compares the product of the two branch-propagation counts over candidates from the seed low/high ends, middle $y_L$, carries, $x_H$ and $D$. It commits to six dynamic decisions before handing the leaf to native CDCL. [Exhaustive propagator check](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb2/check_automaton.cpp) · [Check result](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb2/automaton_check.json) · [Dynamic trials](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb2/dynamic.jsonl)

| Configuration | 12 | 14 | 16 | 18 | 20 | 22 | 24 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Lookahead, core clauses | 5,312 / 0.121 | 49,191 / 1.254 | 56,412 / 2.243 | 1/2 complete | 1/2 complete | — | — |
| Lookahead + external carry DP and GJ | 5,234 / 0.119 | 23,085 / 0.629 | 41,340 / 1.790 | 1,977,388 / 160.462 | 1,259,897 / 139.922 | 0/1 complete | — |

The longer paired 22-bit runs retain each trial individually.

| Trial | 22-bit configuration | End | Conflicts | Decisions | Propagations | Wall s |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | default / base | UNSAT | 6,093,651 | 10,180,879 | 1,866,509,357 | 684.005 |
| 1 | native / carry | cap | 5,257,902 | 7,607,637 | 1,916,409,736 | 704.421 |
| 2 | default / base | UNSAT | 2,373,112 | 3,917,481 | 782,933,715 | 217.469 |
| 2 | gauss / carry | UNSAT | 4,891,476 | 7,405,650 | 2,313,453,009 | 542.287 |
| 2 | native / carry | UNSAT | 3,670,608 | 4,971,990 | 1,263,954,147 | 325.565 |

| Configuration | 12 | 14 | 16 | 18 | 20 | 22 | 24 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Differential-first DP | 3,790 / 0.149 | 14,366 / 1.014 | 35,931 / 2.157 | 251,853 / 19.250 | 1,236,714 / 117.289 | — | — |
| Carry-first DP | 15,526 / 0.484 | 188,776 / 11.311 | 1/2 complete | 488,784 / 36.222 | 1,192,330 / 115.597 | — | — |

The fixed-order suite partitions on the first $\min(8,n-8)$ selected bits and reuses one incremental solver across all cubes. The orders are low seed bits, high seed bits, middle-first $y_L$, carries of $u+G$, and low $x_H$ bits. These are explicit top-level decisions. CMS retains its normal internal branching policy below the cut.

| Configuration | 12 | 14 | 16 | 18 | 20 | 22 | 24 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| low | 6,585 / 0.102 | 18,204 / 0.470 | 81,152 / 3.255 | 338,648 / 19.078 | 0/2 complete | — | — |
| high | 7,655 / 0.134 | 25,452 / 0.660 | 79,702 / 3.011 | 333,946 / 19.207 | 0/2 complete | — | — |
| ymid | 14,457 / 0.214 | 30,684 / 0.655 | 44,411 / 1.322 | 292,416 / 11.649 | 0/2 complete | — | — |
| carry | 5,515 / 0.086 | 19,222 / 0.404 | 44,371 / 1.353 | 261,760 / 10.149 | 0/2 complete | — | — |
| xh | 4,718 / 0.087 | 16,203 / 0.347 | 52,357 / 1.662 | 194,858 / 8.435 | 1/2 complete | — | — |

### Propagation inside the CaDiCaL CDCL loop

I also implemented native C++ IPASIR-UP callbacks on CaDiCaL 1.9.5. The public dense XOR rows are removed from CNF and enforced by the external eliminator. Each derived XOR unit has an explicit explanation from the contributing original row combination. Each automaton unit or conflict has a clause justified by the current assignments in its round. CaDiCaL consumes these reasons during conflict analysis. A complete-model callback independently checks the public rows. The output-only control watches the public output variables. A second Gaussian-only control watches exactly the same interface variables as the carry runs, isolating the effect of invoking the automata. The other controls run carry propagation on every changed scope or once per sixteen scope changes.

The reversible implementation maintains an RREF basis as output assignments arrive. Removing an assigned pivot creates at most one row requiring a new pivot. Saved basis states permit exact rollback. The carry engine caches admissible arcs for each column and updates forward and backward origin labels from the range of changed columns. An independent brute-force test checked **1,500** random Gaussian restrictions and backtracks, including **680** inconsistent systems. The cached automaton passed the same 1,000 full-support checks as the original. [Internal callbacks](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb2/ipasir.cpp) · [Reversible propagation](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb2/incremental.h) · [Gaussian verification](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb2/gauss_check.json) · [CaDiCaL 1.9.5 interface](https://github.com/arminbiere/cadical/blob/rel-1.9.5/src/cadical.hpp)

| Configuration | 12 | 14 | 16 | 18 | 20 | 22 | 24 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CaDiCaL + public Gaussian rows | 5,578 / 0.276 | 18,213 / 1.054 | 71,418 / 7.423 | 257,550 / 39.776 | 1/2 complete | — | — |
| Same watched interface, GJ only | 5,674 / 0.285 | 18,858 / 1.018 | 69,073 / 7.360 | 236,847 / 30.976 | 0/2 complete | — | — |
| CaDiCaL + Gaussian rows + full carry DP | 4,581 / 0.358 | 17,844 / 1.755 | 55,224 / 5.692 | 236,621 / 51.938 | 0/2 complete | — | — |
| CaDiCaL + Gaussian rows + carry DP every 16 changes | 5,000 / 0.250 | 19,974 / 1.397 | 59,656 / 4.976 | 235,118 / 35.913 | 0/2 complete | — | — |
| CaDiCaL + reversible GJ + cached carry columns | 4,912 / 0.234 | 19,335 / 1.277 | 51,688 / 5.479 | 231,806 / 38.681 | 1/2 complete | 0/2 complete | 0/2 complete |
| Reversible + shorter carry reasons | 4,720 / 0.301 | 21,631 / 1.504 | 57,588 / 6.841 | 237,318 / 40.819 | — | — | — |

| Engine, 16-bit trial 0 | Conflicts | DP calls | DP unit candidates | DP conflicts | GJ unit candidates | GJ conflicts | Requested reasons | CPU s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| up-full | 51,837 | 135,516 | 194,221 | 237 | 12,195 | 867 | 45,851 | 5.732 |
| up-linear | 67,436 | 0 | 0 | 0 | 43,356 | 579 | 17,397 | 6.284 |
| up-sparse | 65,550 | 8,050 | 23,012 | 9 | 39,872 | 539 | 18,258 | 5.129 |
| up-incremental | 52,576 | 129,513 | 182,225 | 182 | 6,737 | 314 | 47,496 | 5.125 |
| up-reasons | 55,200 | 130,077 | 113,758 | 137 | 9,959 | 281 | 31,757 | 6.546 |
| up-observed | 62,553 | 0 | 0 | 0 | 27,039 | 391 | 11,735 | 5.511 |

A further reason-minimization variant attempts to drop four groups of antecedents from long explanations. Each successful deletion is certified by an exact carry infeasibility check under the reduced assignment. The raw records count deletion queries and removed literals. [Reason experiments](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb2/reasons.jsonl)

The callback columns count generated candidates, which can overlap with subsequent CNF propagation. The reason count records requests actually made by the solver. The raw incremental records include Gaussian push/rollback and column cache counters. [IPASIR-UP trials](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb2/ipasir.jsonl) · [Incremental trials](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb2/incremental.jsonl)

### Matched encoding exponents

These OLS fits use trial 0 and trial 1, unlike the primary 1-and-2 panel. Each row states every jointly completed width used. The fit excludes censored endpoints. Differences between unequal width sets are descriptive.

| Solver and encoding | Paired completed widths | Conflict slope | Time slope |
| --- | --- | --- | --- |
| CMS RREF | 12, 14, 16, 18, 20 | 0.94761 | 1.16397 |
| CMS light | 12, 14, 16, 18, 20 | 0.92172 | 1.20156 |
| CMS redundant light | 12, 14, 16, 18, 20 | 0.93994 | 1.22342 |
| CMS differential carries | 12, 14, 16, 18, 20 | 0.94107 | 1.20813 |
| CMS inverse redundant | 12, 14, 16, 18, 20 | 0.98981 | 1.18177 |
| CMS both differential intervals | 12, 14, 16, 18, 20 | 0.95089 | 1.08902 |
| CMS external carry / lookahead | 12, 14, 16, 18, 20 | 1.11213 | 1.41976 |
| CMS differential-first | 12, 14, 16, 18, 20 | 1.04158 | 1.17414 |
| CaDiCaL ordinary CNF | 12, 14, 16, 18, 20 | 0.96570 | 1.24718 |
| up-linear | 12, 14, 16, 18 | 0.92793 | 1.21620 |
| up-observed | 12, 14, 16, 18 | 0.90116 | 1.15747 |
| up-full | 12, 14, 16, 18 | 0.93511 | 1.16202 |
| up-sparse | 12, 14, 16, 18 | 0.91225 | 1.16666 |
| up-incremental | 12, 14, 16, 18 | 0.90502 | 1.21065 |
| up-reasons | 12, 14, 16, 18 | 0.91839 | 1.17177 |

Independent uniform target controls include 0 complete zero-solution proofs. [Uniform-target measurements](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb2/uniform.jsonl)

| Bits | Trial | End | Solutions | Conflicts | Wall s |
| --- | --- | --- | --- | --- | --- |
| 12 | 0 | UNSAT | 1 | 5,857 | 0.302 |
| 12 | 1 | UNSAT | 2 | 5,693 | 0.186 |
| 14 | 0 | UNSAT | 1 | 22,710 | 0.792 |
| 14 | 1 | UNSAT | 2 | 17,254 | 0.756 |
| 16 | 0 | UNSAT | 2 | 44,892 | 2.014 |
| 16 | 1 | UNSAT | 1 | 53,655 | 2.759 |
| 18 | 0 | UNSAT | 1 | 346,074 | 27.187 |
| 18 | 1 | UNSAT | 1 | 89,760 | 6.102 |
| 20 | 0 | cap | 0 | 1,319,521 | 134.902 |
| 20 | 1 | UNSAT | 2 | 908,751 | 55.578 |

## The 64-bit obstruction measured on exact cubes

Each row below pools 512 random anchors for each of two matrix trials and three geometries. The free bits are the lowest $f$, the highest $f$, or $f$ uniformly selected positions. For each cube we enumerate every physical output, compute exactly which output bits vary, and compute the true affine hull dimension of the physical pairs and their syndromes. “Unknown rank 64” counts cubes where the columns of the varying output bits span all syndromes. “Syndrome hull 64” counts cubes whose actual syndromes affinely span all syndromes.

| Free seed bits | Cubes | Mean varying output bits | Unknown rank 64 | Physical hull dim. | Syndrome hull 64 |
| --- | --- | --- | --- | --- | --- |
| 1 | 3072 | 62.5 | 1037 | 1–1 | 0 |
| 2 | 3072 | 109.2 | 3072 | 3–3 | 0 |
| 3 | 3072 | 124.1 | 3072 | 7–7 | 0 |
| 4 | 3072 | 126.0 | 3072 | 15–15 | 0 |
| 5 | 3072 | 126.7 | 3072 | 31–31 | 0 |
| 6 | 3072 | 127.3 | 3072 | 63–63 | 0 |
| 7 | 3072 | 128.0 | 3072 | 122–127 | 3072 |
| 8 | 3072 | 128.0 | 3072 | 124–128 | 3072 |
| 12 | 3072 | 128.0 | 3072 | 128–128 | 3072 |

For a fixed physical cube with affine dimension $h\ge64$, an independent uniformly random full-row-rank matrix projects its affine hull surjectively with probability $\prod_{i=0}^{63}(1-2^{i-h})/\prod_{i=0}^{63}(1-2^{i-128})$. This follows by restricting a random linear map to a basis of the hull and conditioning on full row rank. The smallest measured seven-free-bit physical hull had dimension 122. For any such fixed cube, a union bound gives a random-matrix failure probability less than approximately $2^{-58}$. Within each 512-anchor matrix-and-geometry stratum, zero observed rank failures give a one-sided 95% binomial upper limit of 0.584% on the failure frequency under independent anchor sampling. The measured ranks explain the lack of pure GF(2) rejections on these seed cubes. Auxiliary-variable branching, nonlinear learned relations, non-coordinate partitions and worst-case matrices lie outside this measurement. [Packed rank experiment](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb2/hull.cpp) · [Rank histograms](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb2/hull.jsonl)

### Direct 64-bit root runs

All root rows below were CPU-capped. Matrix construction and search both occur at actual width 64. No extrapolation from eight-bit cubes is used here.

| Trial | Engine / augmentation / rows | Conflicts | Decisions | Propagations | CPU s | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | cadical / base / rref | 22,505 | 51,230 | 31,851,543 | 5.269 | 59.5 |
| 0 | gauss / base / hybrid | 6,501 | 19,873 | 8,734,743 | 5.019 | 26.4 |
| 0 | gauss / base / light | 6,501 | 19,873 | 8,742,336 | 5.017 | 26.5 |
| 0 | gauss / base / rref | 4,095 | 28,742 | 9,598,619 | 5.071 | 23.7 |
| 0 | gauss / inverse / rref | 3,583 | 12,694 | 7,011,400 | 5.049 | 41.7 |
| 0 | native / carry / rref | 9,728 | 25,527 | 6,341,418 | 5.100 | 40.9 |
| 0 | widegauss / carry / rref | 10,751 | 30,872 | 3,409,098 | 5.083 | 42.0 |
| 1 | cadical / base / rref | 12,507 | 38,691 | 36,061,345 | 5.499 | 58.6 |
| 1 | gauss / base / hybrid | 4,689 | 28,001 | 9,625,854 | 5.014 | 55.7 |
| 1 | gauss / base / light | 4,924 | 30,379 | 9,892,796 | 5.035 | 55.5 |
| 1 | gauss / base / rref | 4,095 | 28,440 | 9,179,705 | 5.127 | 24.4 |
| 1 | gauss / inverse / rref | 4,038 | 20,692 | 6,584,028 | 5.047 | 44.8 |
| 1 | native / carry / rref | 11,519 | 24,869 | 7,335,443 | 5.093 | 38.4 |
| 1 | widegauss / carry / rref | 5,119 | 23,534 | 8,293,471 | 5.154 | 35.3 |

A second independent 64-bit Stern experiment built a rank-64 basis of weights 15–18 for trial 1 as well. Its 64 rows have weights 15 once, 16 four times, 17 forty times and 18 nineteen times. “sternhybrid” adds those to the RREF. [C++ Stern sampler](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb2/stern.cpp) · [Reproducible bases](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb2/stern64.json) · [Second-matrix runs](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb2/stern.jsonl)

| Basis, trial 1 | Free bits | End | Conflicts | Wall s |
| --- | --- | --- | --- | --- |
| stern | 64 | cap | 4,607 | 6.071 |
| stern | 8 | UNSAT | 438 | 0.297 |
| sternhybrid | 64 | cap | 5,441 | 6.038 |
| sternhybrid | 8 | UNSAT | 338 | 0.289 |

On the same two 64-bit cubes per matrix, one planted and one independent, the light-basis and RREF comparisons were as follows.

| Trial | Basis | Minimum row weight | Maximum row weight | Cubes | Median conflicts | Median wall s |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | rref | 23 | 40 | 2 | 359 | 0.196 |
| 0 | light | 15 | 18 | 2 | 3,224 | 0.874 |
| 0 | hybrid | 15 | 40 | 2 | 418 | 0.194 |
| 1 | rref | 25 | 40 | 2 | 364 | 0.187 |
| 1 | stern | 15 | 18 | 2 | 448 | 0.293 |
| 1 | sternhybrid | 15 | 40 | 2 | 394 | 0.293 |

### Sampled cubes

The following rows use uniformly selected cube assignments, separately from the planted-cube records in the raw file. Values are medians of **observed** counts and times across these runs, including work to a cap. A completion median is unavailable when any underlying run was censored.

| Word bits | Free bits | Completed | Wall s | Conflicts | Decisions | Propagations |
| --- | --- | --- | --- | --- | --- | --- |
| 22 | 8 | 4/4 | 0.073 | 2,317 | 2,860 | 531,152 |
| 24 | 8 | 4/4 | 0.089 | 2,386 | 3,226 | 586,208 |
| 26 | 8 | 4/4 | 0.100 | 2,766 | 4,276 | 701,074 |
| 26 | 12 | 4/4 | 1.174 | 17,736 | 20,025 | 6,389,536 |
| 26 | 16 | 4/4 | 9.003 | 104,429 | 128,055 | 42,500,790 |
| 28 | 8 | 4/4 | 0.062 | 972 | 1,396 | 394,227 |
| 28 | 12 | 4/4 | 1.100 | 12,816 | 15,058 | 5,178,238 |
| 28 | 16 | 4/4 | 10.392 | 99,124 | 114,650 | 42,310,440 |
| 64 | 8 | 4/4 | 0.209 | 418 | 1,345 | 919,684 |
| 64 | 12 | 4/4 | 5.822 | 9,004 | 11,122 | 21,010,491 |
| 64 | 16 | 0/4 | 15.916 | 25,856 | 33,566 | 59,636,314 |

A partition into $2^{64-f}$ cubes allows only $2^{f-9}$ GPU-seed equivalents per cube under a $2^{55}$ budget, including preparation. That is **0.5** seed equivalents with eight free bits, **8** with twelve and **128** with sixteen. These static-cube runs use a freshly constructed solver for each cube. Shared incremental search can reuse learned clauses and amortize initialization. [8-bit slices](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb2/slices.jsonl) · [Larger slices](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb2/wide.jsonl)

## Hardware calibration and extrapolation

The supplied $465\times10^9$ rate gives **21.52 hours** for $2^{55}$ seed equivalents and **459.1 days** for $2^{64}$. I also measured the complete folded predicate, including both 64-bit mixers and all dense checks, on the local RTX 5080. Across two matrices and three equivalent bases, the median of the six eight-row-prefilter rates was **131.38 billion seeds/s**. Each rate uses eight CUDA-event-timed $2^{30}$-seed runs after a warm-up. The kernels check eight rows unconditionally, then reject on the first failing remaining row. The $2^{22}$-seed check at each setting matched an independent CPU scan. Further kernel optimization could raise this measured rate. At that rate the $2^{55}$ time budget is **76.18 hours**. [CUDA kernel](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb2/dense_gpu.cu) · [Timing samples](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb2/gpu.jsonl)

At width 20 the observed forward solver took **46.1–63.3 µs per conflict**, or **21.5–29.5 million** supplied-rate seed evaluations. The local full-predicate GPU rate gives **6.1–8.3 million**. A single-core direct scalar scan at width 24 ran at a median **100.7 million seeds/s**. That CPU rate makes a conflict worth thousands of scalar checks and explains why the backend used for calibration matters. The ratios compare elapsed time on the stated devices.

Two longer 64-bit forward Gaussian root runs reached a median **742 conflicts/s** over 40 CPU seconds per matrix. If that initial rate were sustained throughout the proof, the supplied-rate $2^{55}$ budget would allow **57.5 million conflicts** in total. Anchoring at the measured 22-bit conflict median would then require a conflict slope no higher than **0.0896** over the remaining bits. Solver throughput can change over a long proof. [40-second root measurements](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb2/deep64.jsonl)

Extending the observed paired wall-time slope from width 22 gives approximately **$2^{98.3}$ supplied-rate seed equivalents** at width 64. This is a conditional extrapolation over 42 bits. Even holding the earlier one-round wall slope fixed at 0.77470 from the measured two-round anchor gives **$2^{80.1}$**. The target would need a qualitative change in scaling, a large constant-factor improvement, or both. Across the measured jobs, the peak solver-process RSS in the recorded grid was **168.2 MiB**. A general hardness bound remains open.

## Control using exact word evaluations at the leaves

The carry-guided split branches whenever the unknown seed bit determines the next carry. A fixed carry advances without a branch. Remaining required splits use free seed bits. The residual scan exhausts each empty cube and stops at the first match in each nonempty cube. The positive-cover encoding uses a selector per surviving cube and lets the unmodified CDCL solver enumerate its solutions to UNSAT. Each run is exact, but the rejection certificate explicitly pays for the word evaluations. At 28 bits every completed positive-cover run evaluated at least **99.99970%** of all seeds before counting the remaining CDCL work.

| Bits | Backend | Free bits | Word evaluations, min–max | Median conflicts | Median decisions | Median props | Median scan + solve s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 12 | gauss | 10 | 3,092–3,208 | 3,558 | 4,092 | 348,960 | 0.110 |
| 12 | cadical | 10 | 3,092–3,208 | 2,778 | 2,963 | 651,635 | 0.180 |
| 14 | gauss | 10 | 14,239–15,732 | 5,270 | 6,424 | 548,030 | 0.227 |
| 14 | cadical | 10 | 14,239–15,732 | 4,751 | 5,280 | 1,177,361 | 0.264 |
| 16 | gauss | 10 | 64,659–64,669 | 7,297 | 8,871 | 1,087,466 | 0.317 |
| 16 | cadical | 10 | 64,659–64,669 | 5,093 | 5,758 | 1,712,425 | 0.256 |
| 18 | gauss | 10 | 260,406–261,546 | 6,970 | 8,458 | 1,141,348 | 0.387 |
| 18 | cadical | 10 | 260,406–261,546 | 5,846 | 7,146 | 1,715,973 | 0.305 |
| 20 | gauss | 10 | 1,047,859–1,047,964 | 3,796 | 4,598 | 700,907 | 0.193 |
| 20 | cadical | 10 | 1,047,859–1,047,964 | 3,613 | 4,506 | 1,744,423 | 0.252 |
| 22 | gauss | 10 | 4,192,810–4,193,841 | 5,162 | 6,574 | 1,013,494 | 0.334 |
| 22 | cadical | 10 | 4,192,810–4,193,841 | 4,286 | 4,860 | 2,037,025 | 0.337 |
| 24 | gauss | 12 | 16,771,221–16,773,388 | 18,909 | 21,884 | 4,863,206 | 1.473 |
| 24 | cadical | 12 | 16,771,221–16,773,388 | 15,384 | 17,642 | 8,722,212 | 1.740 |
| 26 | gauss | 12 | 67,104,642–67,106,440 | 13,906 | 16,036 | 4,245,529 | 2.001 |
| 26 | cadical | 12 | 67,104,642–67,106,440 | 18,563 | 22,250 | 10,840,240 | 2.524 |
| 28 | gauss | 12 | 268,434,639–268,434,976 | 12,342 | 15,297 | 3,639,900 | 3.483 |
| 28 | cadical | 12 | 268,434,639–268,434,976 | 12,743 | 16,120 | 7,618,953 | 4.079 |

[Carry-guided leaf enumerator](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb2/wordcut.cpp) · [Compressed positive-cover runs](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb2/cover.jsonl) · [Negative-cube clause control](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb2/wordcut.jsonl)

## Reproduction

Run `bash build.sh` from this directory. `python3 experiment.py 16 0 --backend gauss --extra carry` executes one enumeration with native XOR and differential constraints. `python3 experiment.py 16 0 --backend native --extra carry --depth 6` enables the external propagator. `python3 batch.py compare 2` runs the matched reduced-width comparisons using the existing Python 3.12 PySAT wheel. The batch driver skips existing records with the same full job specification, including a recorded cap. `python3 report.py` rebuilds the CSV and this report. The optional plot uses Matplotlib. Run `bash build.sh gpu` to compile the CUDA benchmark. Dependency headers, the CMS shared object and the original 64-bit light basis are read from sibling Way 1 and Way 2 directories. [Batch driver](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb2/batch.py) · [Build commands](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb2/build.sh) · [Plot source](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb2/plot.py)
