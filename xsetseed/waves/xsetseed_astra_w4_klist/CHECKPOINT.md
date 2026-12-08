## Initial reductions

For a dyadic modulus of width m, a suffix of k unknown inverse-output bits contributes precisely the union of the clipped intervals [n-k-i b,n-i b), including i=0, below m and above zero. Moving m through an occupied interval trades one hidden digit bit for one modulus bit; moving through a gap loses a modulus bit with no benefit. This establishes a one-dimensional optimization for the uncoupled model.

A separate low-prefix constraint survives the inverse chart. For r = max(0,n-2b-k), the bottom r bits of both first-shift outputs are unary functions of their respective anchors. Their joint support is the carry language for two lanes of addition by G at positions 0 and a. This constraint is exact as a necessary test; the cost of reporting compatible pairs matters for an exponent improvement.

The earlier one-round exponent concerns a fixed modular offset in the middle. Its matrix-cut deficiency has mean exactly one completion per independently selected prefix when the target is uniform and the cut is balanced, including singular halves. A coarsened offset still needs its own prefix-language count.

## Explicit saturation family

Let B=2^a, G=B(B-1), and u=i+B^2 j with i<B and j<2^(n-2a). The raw middle limb is zero on the left and all ones on the right. Consequently the physical D=A_a(u+G)-A_a(u) takes every value B^2-1-2(i+B j). There are exactly 2^(n-a) distinct members in this certified subset. Set K1=1+2^(n-1), so every certified delta is D+2^(n-1).

For k=floor(n/2), every pair of proposed low-k A_b values can be realized with one of these offsets. Choose left high y base H=2^(2b) or 2^(2b)+2^k; the right base is H+B^2-2^k+2^(n-1) modulo 2^n. Complete each low word uniquely to its prescribed A_b label. The two base choices flip the XOR of the y parities, so choose the odd-difference pair. Subtracting the multiplier's top-bit displacement, D belongs to [B^2-2^(k+1)+1,B^2-1] modulo 2^n, contained in the physical progression. The two low labels therefore cannot prune at all after union over physically attainable deltas. The same conclusion applies to any coarsening of the genuine offsets.

## Forward carry compatibility and multi-list obstruction

For r<=min(a,n-a), take G=2^a h with the low r bits of h alternating from bit zero equal to one. The two low r first-shift words x,x' obey the exact Cayley relation x XOR x' in S, where S consists of d with d0=1 and no adjacent zeros. Every pair is physically realized. Its bipartite graph has just two components. Any exact equality-tag index for all its edges is a biclique cover. Disjoint consecutive coordinate pairs force disjoint four-symbol alphabets at each such pair. Every biclique has at most O(2^r) edges; the full graph has 2^r F_(r+1) edges. Mean row replication across the two sides is at least Omega((phi/sqrt(2))^r). Restricted between guard bits, the relation is exactly a product of four-symbol inequalities and the optimal replication exponent is log2(3/2) per two active bits plus a guard.

On an arbitrary output graph, odd multiplication changes no 2-adic valuation. The exact mixed modular derivative of x XOR u XOR v is -2 q [(u AND v)-2(x AND u AND v)]. Its valuation is exactly 1+v2(u AND v) unless it vanishes modulo the chosen word. A random rate-half graph has generalized support at least n+h-O(1) for every linear-size h-dimensional direction space. These facts bound the number of carry-exception coordinates needed when splitting four summands even after a change of basis.

## Verified deliverables

The unequal second-round cut gives a certified 0.82756911963n expected exponent for one low-offset class, with an arbitrary observation matrix and free high offset bits. The standalone solver accepts arbitrary odd multipliers and an arbitrary full-rank matrix. Both independent implementations agree with exhaustive checks at every requested toy width. The full merged-offset barrier extends to unequal cuts and, up to an exponentially small excluded fraction at the balanced cut, to an odd stride of full bit length. REPORT.md contains the proofs, scope and native section results. No full two-round exponent improvement was established.
