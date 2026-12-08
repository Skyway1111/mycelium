# Exhaustive xoroshiro128++ two-output inversion on one RTX 5080

**Eight fresh native output pairs averaged 0.273556 seconds per exhaustive solve.** The unmodified PseudoGravity binary averaged 105.581041 seconds on the same inputs and GPU, a **385.96× aggregate speedup**. The Wave 2 collision took **0.276984206 seconds** and yielded both original states. Timings cover a new process for every target, including CUDA initialization, every search prefix, validation, result transfer and exit.

## Full passes

| Target | Stock reference, s | Wave 3 GPU, s | Speedup | Exact GPU logical nodes | GPU states | Stock states |
|---|---:|---:|---:|---:|---:|---:|
| Wave 2 collision | 104.550582675 | 0.276984206 | 377.46× | 56,129,612,711 | 2 | 1 |
| Fresh 1 | 104.766363992 | 0.281504541 | 372.17× | 58,132,664,457 | 3 | 3 |
| Fresh 2 | 104.750936281 | 0.267153110 | 392.10× | 53,932,853,757 | 2 | 2 |
| Fresh 3 | 105.482873988 | 0.256109587 | 411.87× | 50,632,848,831 | 2 | 2 |
| Fresh 4 | 106.079478654 | 0.272347379 | 389.50× | 55,263,392,155 | 1 | 0 |
| Fresh 5 | 105.577524359 | 0.281167904 | 375.50× | 56,992,822,557 | 1 | 1 |
| Fresh 6 | 105.587971846 | 0.281716926 | 374.80× | 58,278,953,761 | 2 | 2 |
| Fresh 7 | 105.997610495 | 0.296053937 | 358.03× | 64,077,326,925 | 2 | 2 |
| Fresh 8 | 106.405571439 | 0.252395958 | 421.58× | 52,627,362,721 | 2 | 2 |
| Uniform pair, empty | 106.318707987 | 0.273735108 | 388.40× | 54,466,790,477 | 0 | 0 |

Across the eight fresh pairs the medians were **0.276758 s** and **105.582748 s**. The arithmetic mean of the eight individual speedups was **386.94×**. The GPU visited a mean of **56,242,278,145.5 logical binary nodes**, or **2^35.711**. Each stock pass tested exactly **1,099,511,627,776 complete 40-bit guesses**. The CPU solver visited a mean of 65,103,703,164.75 logical nodes on these same fresh pairs. [Per-target times, input words, plants and operation counts](timings.csv) · [Every recovered state](solutions.csv) · [Timing chart](timings.html)

## Collision and result collection

The target was `d8e2ccd2b51b1139 5fe7c3ca0e577218`. Both states below reproduce both output words under the native unsigned transition.

| Initial lo | Initial hi | Stock reference | Corrected reference collector |
|---|---|---|---|
| `c936bbf7b4ee3280` | `a625cbde537f4d96` | 32 printed transcripts | Recovered |
| `f2bb1e7ff692b4cf` | `3b7a5493e096aa75` | Omitted | Recovered |

The reference accepts any guess that reconstructs a state giving both outputs. Several guesses can reconstruct the same state. Its kernel uses `atomicInc(counter, 7)`, which wraps the counter to zero after eight hits. The host reads that counter as the number of results for the batch. This explains both omissions in the table. Fresh 4 is particularly easy to misread because the stock binary completed the entire search and printed zero results on a planted input. [Reference kernel and host](/home/Matthew/claude-code/mycelium/decoration/ref/from2nextlongs.cu:808) · [NVIDIA atomicInc semantics](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-programming-guide/index.html#atomicinc)

The separate reference build uses an incrementing counter, a 65,536-entry result buffer and a checked overflow failure. It preserves the original guess-to-state kernel arithmetic, native validator, CLI and launch geometry. Its collision pass reported 48 transcripts representing the two states. All 16 transcripts for the omitted state fell in two batches of exactly eight, numbered 397 and 457 from zero. Fresh 4 had the same failure in batches 39 and 99. Its recovered state was `d67e8b24aa5e82b2 85ee92ff6a1bd003`. The stock timings above come from the original source. [Collector build script](collector.py) · [Stock collision output](logs/reference-0.txt) · [Corrected collision output](logs/collector-0.txt)

## GPU search

Every genuine state defines one transcript in the Wave 2 41-coordinate order. The Wave 2 affine closure determines the state at a complete consistent transcript. The GPU enumerates both values of every unrestricted decision. It rejects a prefix only when a necessary carry constraint fails. [Wave 2 derivation](/home/Matthew/claude-code/mycelium/decoration/waves/deco_w2_xoro_sub38_crusher/REPORT.md) · [CUDA implementation](xoro2_gpu.cu) · [Generator](generate.py)

- Each CUDA thread evaluates 32 paths in an unsigned 32-bit mask. The first kernels compact live prefixes at depths 24 and 31. At depth 31 a second filter applies conditional affine deductions. Bits 31–35 then supply 32 children per parent. Each warp packs surviving children into shared memory before testing the five final bits.
- A gate permits exactly four triples satisfying `w = u & v`. A known parity can imply a second linear relation. The generator searches for contradictions among these conditional rows on fixed synthetic training assignments. Each emitted predicate checks the premises needed for its affine conclusion. Sampling chooses which valid deductions to emit. Removing a predicate expands the search. Generation used seed 5080 and 32,768 bit lanes independently of the benchmark pairs. The release retains 21 of 80 additional predicates found in the eight-pass depth-31 compilation. [Conditional proof extraction](learn.py) · [Bounded propagation](propagate.py) · [Generation log](logs/release-generator.txt)
- The suffix reuses 97 prefix-dependent Boolean values packed into four 32-bit words per parent. At depth 40 it tests four native conflicts and six additional projected conflicts. The last stage filters further, reconstructs the low state word and computes the high word as `rotr(output0 - lo, 17) - lo` modulo 2⁶⁴. The device checks the second raw output. The host checks the recovered state's 41 transcript coordinates before reporting it.
- Node counts charge every intermediate binary level traversed by a batch, including failing children. Depths 0–24 are a complete binary tree. Each surviving depth-24 prefix visits all 254 descendants through depth 31. The same calculation uses the exact live populations at depths 31 and 36. A device population count supplies visits to depth 41. Each per-target log includes the 42 level counts. [Collision counts](logs/gpu-0.txt)

An uncapped build with all 80 depth-31 predicates visited **49,550,682,311.5 nodes** per fresh pair on average, or **2^35.528**, and averaged **0.302687 seconds**. The 21-predicate release keeps this kernel spill-free. Both measured means exceed 2^34. Wave 2’s adaptive 2^30.840 estimate applies to a different CPU branching policy. Run `make full-frontier` to build the uncapped variant. [Uncapped build](logs/frontier-build.txt)

## Measurement and reproduction

The GPU, exhaustive CPU solver and corrected reference collector agreed on every state across all ten targets. The audit checked all 512 batch boundaries per reference pass, replayed every reported state, and verified the stock per-batch hit counts modulo eight. [Agreement audit](logs/agreement.txt) There were **17 recovered states** across the nine native pairs and **zero** on the uniform empty control. The CPU collision rerun took 153.820148090 s and independently visited exactly 62,733,861,853 nodes. The CPU empty-control run visited 64,228,129,739 nodes in 158.317205751 s.

The machine had one display-attached GeForce RTX 5080 with 84 SMs and a Ryzen 7 7800X3D. Both CUDA programs were compiled with CUDA 13.5.37, `-O3` and native `-arch=sm_120`. GPU benchmarks ran serially. CPU validation overlapped a portion of the reference measurements. The final release timings followed the CPU runs. The driver managed clocks and power. Each table entry is one measured process per program and target. The release uses a fixed compiler seed and strips the temporary filename from debug symbols. Two independent builds produced a byte-identical executable. An earlier default-symbol build averaged 0.299168 seconds and matched every release node count and state set. [Build verification](logs/reproduction.txt) The stock binary used its default full range, 512 batches of 2³¹ threads, 256 threads per block. [Device, compiler and hashes](logs/hardware.txt) · [Harness](bench.py)

All seven release kernels have zero compiler-reported register spills. The suffix uses 240 registers per thread and 8,192 bytes of shared memory per 128-thread block. Its static machine code contains 1,453 LOP3 instructions out of 2,152 instructions. [ptxas output](logs/release-build.txt) · [Runtime occupancy](logs/occupancy.txt) · [SASS counts](logs/sass.csv)

Fresh targets were the outputs of eight random 128-bit states from Python's `Random(0x32a5080)`. The empty control was the second uniform raw pair generated with seed `0x50803a`. The empty case and the known collision are excluded from the fresh-pair statistics. The same targets were reused while comparing GPU implementations. The build also passed 4,096 independent planted transcript checks, including the literal all-zero state. [Planted validation](logs/validation.txt)

Run from this directory.

```sh
make -j2 all
make check
./xoro2_gpu --info
./xoro2_gpu 0xd8e2ccd2b51b1139 0x5fe7c3ca0e577218
python3 -B bench.py gpu --group
python3 -B bench.py reference
python3 -B bench.py collector
python3 -B bench.py cpu --workers 8
python3 -B summarize.py
```
