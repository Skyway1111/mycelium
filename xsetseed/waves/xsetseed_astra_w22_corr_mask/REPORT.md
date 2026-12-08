# Wave 22A · Correlated masks and multiplier measure

Three separated raw bands, one crossing \(2b\), give **time \(56.475T\) at final-multiplier deficit \(2.7112T\)**. A fixed point closer to the limiting measure gives **\(56.495T\) at deficit \(2.54224T\)**. Both allow arbitrary odd \(K_1\), stride \(G\), and full-rank observation matrix \(M\). Two raw bands with genuinely separated product intervals reach **\(2.98725T\)** at the same \(56.475T\) time.

| Question | Result |
|---|---|
| Two missing digits, uniform masks | Exact mean growth \(((9+\sqrt{13})/4)^k\) up to a constant factor. The exponent is \(1.65598730\ldots\) bits per site. |
| Real three-digit completion, uniform masks | Exact mean growth \(((18+\sqrt{130})/8)^k\) up to a constant factor. |
| Complete mask-cell covers | Fixed signed sites with ideal \(2^{-r}\) credit have sharp saving/unary ratio **\(0.50780932\ldots\)**. Even arbitrarily translated exact cell unions obey \(D\le L+O(1)\). Both charges have optimal balanced exponent **\(56.5T\)**. |
| First multiplier | **\(7.5T\)** remains sharp for the mask-cell support charge on any preselected complete cover, even with exponentially many different exact cell supports. Multiplier-adaptive covers with a subexponential menu of merged-run shapes obey the same wall. |
| Final multiplier | **\(2.5T\)** remains the limiting deficit for the independent downward-copy charge on arbitrary fixed numbers of upper raw bands, including asymmetric and seam-crossing layouts. |

All times are uniform-target expectations for exact enumeration at every target. A deficit \(dT\) means a fraction \(2^{-dT+o(T)}\) of **distinct odd multipliers**. The unrestricted all-parameter reporting exponent and improvements beyond these two restricted measure barriers remain open.

## 1. Exact difference counts

Let \(T=n/64\), \(N=2^n\), \(a=\lfloor(30n+32)/64\rfloor\), \(b=\lfloor(27n+32)/64\rfloor\), \(B=2^b\), \(I=K_1^{-1}\), and \(J=K_2^{-1}\). Put \(A_i(u)=u\oplus(u\gg i)\), \(F=K_2 A_b K_1 A_a\), \(w=Jx\), \(y=A_b^{-1}(w)\). We enumerate \(M_LF(u)\oplus M_HF(u+G)=t\). Physical pairs satisfy \(\|I(y_H-y_L)-G\|_N\le W=2(2^{n-a}-1)\). Averaging uniform targets weights each ordered full output pair by \(1/N\). A uniform member of a uniform fiber has independent uniform branch words.

Cut the top \(k\) bits at \(c=n-k\), with \(s=c-2b\ge0\). Write \(D(l,h)\) for the integer pairs \((v-u,(v\oplus h)-(u\oplus l))\), \(0\le u,v<2^k\). The unary mask is the \(k\)-bit \(w\)-digit at \(s\), since \(y_{[s,s+k)}\oplus y_{[s+b,s+b+k)}=w_{[s,s+k)}\). The masks on the two shores are independent under the full-pair law.

**A fixed pair.** Write each XOR as \(z+m-2(z\mathbin{\&}m)\). An injective affine change of coordinates separates the difference into the sum of the signed zero-mask bits and the sum of the signed one-mask bits. These two coordinates use disjoint input bits. Reflect the negative summands about their maxima. In the coordinate for sign \(e\) the resulting integer set is
\[
 \left\{\sum_i d_i2^i:\ 0\le d_i\le t_i\right\},\qquad
 t_i=\mathbf1_{l_i=e}+\mathbf1_{h_i=e}.
\]
Each nonzero run \([j,j+r)\) contributes a factor \(2^r+\sum_{i:t_i=2,\ j\le i<j+r}2^{i-j}\). Its normalized sumset is an interval, since it contains a free binary digit at every site. A zero site separates disjoint translates, since all smaller digits sum to less than the place value after the gap. Multiply the run factors in both coordinates. This gives the exact count in \(O(k)\) arithmetic operations.

For \(a_0\) agreements the sharp exponential range is
\[
           2^{2k-a_0}\ \le |D(l,h)|\ \le 4^{k-a_0}3^{a_0}.
\]
A high block of \(a_0\) constant \(00\) sites achieves the lower exponent within a factor two. Alternating \(00,11\) on that block achieves the upper bound exactly. Put mismatches below the block in both examples. Agreement fraction one already attains both \(1\) and \(\log_2 3\). A prescribed mixture of positive and negative signs generally needs multiple rays. At width two, mask \(01\) on both sides gives both \((1,-1)\) and \((1,3)\).

**Mean and typical exponents.** Maintain cardinality \(C\) and number \(R\) of occupied integer runs for one coordinate. Prepending a less significant site replaces the set by \(2S+[0,t]\). For \(t=0,1,2\) respectively the updates are \((C,C),(2C,R),(2C+R,R)\). Take products for the two coordinates. On the symmetric components \(C_+C_-\) and the average of \(C_+R_-\), \(R_+C_-\), the sign-averaged agreement and mismatch matrices are
\[
 U=\begin{pmatrix}2&1\\1&1\end{pmatrix},\qquad V=\begin{pmatrix}4&0\\0&2\end{pmatrix}.
\]
The initial vector is \((1,1)^t\). Uniform masks give the first entry of \(((U+V)/2)^k(1,1)^t\). The dominant eigenvalue is \((9+\sqrt{13})/4=3.15138781\ldots\). At \(k=7.5T\) this saves **\(2.58009519\ldots T\)** against \(4^k\).

For masks chosen uniformly conditional on exactly \(a_0\) agreements, take coefficient \([x^{a_0}]\) in the first entry of \((V+xU)^k(1,1)^t\) and divide by \(\binom{k}{a_0}\). At \(a_0/k\to\rho\) the log-rate is
\[
 \inf_{x>0}\{\log_2\lambda(x)-\rho\log_2 x\}-H_2(\rho),\qquad
 \lambda(x)=\tfrac12(6+3x+\sqrt{4+4x+5x^2}).
\]
For the lower bound tilt the positive coefficients by \(x^{a_0}\), choosing \(x\lambda'(x)/\lambda(x)=\rho\). The explicit two eigenvalues give mean \(k\rho+O(1)\) and variance \(O(k)\) by two logarithmic derivatives. A coefficient within \(o(k)\) of the mean has polynomial share. Changing one site's orientation replaces one binary generator, changing cardinality by at most a factor two. Coupling adjacent agreement counts and accounting for their binomial factors moves the estimate to the desired coefficient with \(2^{o(k)}\) loss. Endpoints follow from \(U,V\).

For a typical iid mask pair the almost-sure log-rate is **\(1.61620353\ldots\)**. More generally let iid sites agree with probability \(\rho\) and use a fair sign on agreements. Set \(p=\rho/2\). Each coordinate occupies fraction \(1-p\) of the sites. At a zero boundary its preceding run contributes the additional \(\log_2(1+X)\), where \(X\) is the binary fraction of doubled sites read from the high end of that run. In distribution \(X\) equals \(0,X'/2,(1+X')/2\) with probabilities \(p,1-2p,p\), with \(X'\) an independent copy. Run frequencies give \(2(1-p)+2p\,\mathbb E\log_2(1+X)\). The rational moment recurrence and a bounded logarithm tail certify the displayed value at \(p=1/4\).

**Third digit and restoration.** In low-to-high order the physical digits are \(z\oplus m_1\oplus m_0,\ z\oplus m_1,\ z\), with \(m_1\) the known \(w\)-digit at \(s+b\). Both relative masks are independent and uniform on each branch. If the third coordinate literally duplicates an earlier coordinate, the two-coordinate count applies unchanged.

For the physical triple use an injective affine change to coordinates \(z,z\mathbin{\&}m,z\mathbin{\&}m'\), and reflect the left input. Each site has two binary generators \((1,e,f)\), one per shore. For each low output column keep the set of outgoing binary carry vectors. From each carry \(c_0\) and each subset sum \(d\) of the two generators, emit \((c_0+d)\bmod2\) and insert \(\lfloor(c_0+d)/2\rfloor\) into that output's carry set. Distinct low outputs contribute independently. After the last site count each distinct terminal carry. This also computes fixed triple masks. Summing over the 16 ordered symbols gives nine reachable nonempty states with identical transition totals within each carry-set size. Their two rows, in size order, are \((52,4),(66,20)\). The mean is the first entry of the \(k\)-th matrix power times \((1,2)^t\), divided by \(16^k\).

Restoring a tested pair of digits can require \(D-D\). In the two separated coordinates its capacities are \(2t_i\) in place of \(t_i\). The same carry construction gives ten states, six after grouping equivalent rows. Its mean growth factor is the largest root of \(x^4-26x^3+196x^2-480x+288\), divided by four, in \((3.73817830350,3.73817830351)\). This distinguishes a witness test from its restoration cost. [Integer transfers and independent enumerations](/home/Matthew/claude-code/mycelium/xsetseed/waves/xsetseed_astra_w22_corr_mask/counts.py)

## 2. Sharp price of a mask-cell cover

A nonempty rectangle enforcing agreement at \(r\) sites fixes the same specified bit on both shores at each site. Give it the ideal volume multiplier \(2^{-r}\), including when the sites are scattered. Let \(p_t,q_t\) be its side densities and \(w_t\ge0\) its weight in a fractional cover of **all** mask pairs. Set
\[
 \alpha_L=\sum w_tp_t,\quad \alpha_H=\sum w_tq_t,\quad
 \beta=\sum w_tp_tq_t2^{-r_t},\quad
 L=\max(\log_2\alpha_L,\log_2\alpha_H),\quad D=-\log_2\beta .
\]
The two ideal charges are \(n-k+L,\ n-a+3k-D\). Their maximum is at least \(n-a/4+(3L-D)/4\), with equality at \(4k=a+L+D\). When \(L=\ell k,D=d k\) this gives the balanced cut \(a/(4-\ell-d)\) whenever it fits. A separate index per complete mask pair that probes all opposite masks has \(L=k\) and unary exponent \(n\). This accounting already grants product area at the candidate stage and free identification of the chosen cells. Physical anchors conditioned on masks need their own density proof.

Let \(q_*\) be the unique root in \((0,1/2)\) of
\[
             -\log_2 q_*=\frac{2q_*}{1-q_*},\qquad
             \gamma_*=\frac1{q_*}-2=0.5078093270\ldots .
\]
**Every such cover obeys \(D\le\gamma_* L\).** This is the sharp supremum of \(D/L\) over positive-rate covers. The balanced loss is at least **\(0.62304766\ldots L\)**, or that coefficient times \(\ell\) per omitted bit. The single full cell attains the exact optimal time \(n-a/4\). Thresholded soft scores, Hamming balls, asymmetric cells and overlapping randomized covers with a complete fractional coverage guarantee obey this inequality.

For the dual choose uniform left bits and independently keep each bit on the right with probability \(q_*\). Let \(\tau=1-2q_*\), \(v=q_* /(1-q_*)\). On unforced coordinates the two-shore law satisfies \(\mu(A,B)\le(\Pr A\Pr B)^{1/(1+\tau)}\). To see this, complement the right word and factor the positive cube noise through two independent steps of correlation \(\sqrt\tau\). Its one-site \(L^{1+\tau}\to L^2\) bound follows with \(p=1+\tau\) from
\[
 (1+(p-1)x^2)^{p/2}
 \le 1+\tfrac12p(p-1)x^2
 \le ((1+x)^p+(1-x)^p)/2,\qquad |x|\le1.
\]
The even binomial coefficients from order two onward are nonnegative. Tensorize by Minkowski since \(p\le2\), then apply Cauchy–Schwarz to the two steps. This proves the required bound at the optimizing real parameter.

On \(r\) forced sites the mass is \((q_*/2)^r\) and the remaining side densities are \(2^rp_t,2^rq_t\). Using \(1/(1+\tau)=(1+v)/2\) and \(q_*2^{2v}=1\) gives
\[
 \mu(A_t,B_t)\le (p_tq_t)^{(1+v)/2}2^{-vr_t}.
\]
Sum over the cover and apply Hölder with weights \((1-v)/2,(1-v)/2,v\). This gives \(1\le(\alpha_L\alpha_H)^{(1-v)/2}\beta^v\) and the claim.

**Sharpness.** Two families of random rectangles cover the two agreement regimes. A family hitting every assigned pair with probability \(P\) admits an integral cover with \(O(k/P)\) centers by a union bound over \(4^k\) pairs.

* On pairs with at least \(q_*k\) agreements, choose \(r=\eta k\) sites and fair common signs. The hit probability is at least \(2^{-r}\binom{\lceil q_*k\rceil}{r}/\binom{k}{r}\). Each side has density \(2^{-r}\). Thus \(L=h r+O(\eta^2k+\log k)\), \(D=(2-h)r+O(\eta^2k+\log k)\) as achievable charges, with \(h=-\log_2q_*\).
* On the remaining pairs, complement the right word. A fraction \(u\ge1-q_*\) of coordinates now agrees. On both shores use a Hamming ball of signed correlation at least \(\xi\) with a fair center. With \(j(x)=1-H_2((1+x)/2)\), its side density is \(2^{-kj(\xi)+O(\log k)}\). Balancing the disagreements evenly and taking bias \(\xi/u\) on the agreements gives joint hit probability at least \(2^{-ku j(\xi/u)-O(\log k)}\), with integer rounding. The worst \(u\) is \(1-q_*\) by convexity. Here \(r=0\). Writing \(S=j(\xi),C=u j(\xi/u)\), the attainable rates are \(L/k=C-S,\ D/k=2S-C\), up to vanishing errors.

As \(\eta,\xi\downarrow0\), the first ratio tends to \(2/h-1\) and the second to \(1/q_*-2\), since \(j(\xi)\sim \xi^2/(2\ln2)\). These are equal. Match the two unary rates and unite the covers. Every ratio below \(\gamma_*\) is attainable at positive extensive cost in the ideal model. A rational finite-parameter construction certifies \(D/L>0.5077\). The converse also applies to a fixed \(L^{8/5}\)-score scheme whose output is a cover with these cell credits. [Exact brackets, cover parameters and 65,025 finite rectangles](/home/Matthew/claude-code/mycelium/xsetseed/waves/xsetseed_astra_w22_corr_mask/rates.py)

**Arbitrary mask rectangles with an exact difference union.** Even an oracle pricing the literal union \(E_t=\bigcup_{l\in A_t,h\in B_t}D(l,h)\) by its cardinality obeys a universal obstruction. Fix one left mask and one left digit. The right points \((z,z\oplus h)\) are all distinct over \(z,h\), giving \(2^k|B_t|\) distinct differences. Exchanging sides gives
\[
 s_t=\min(1,|E_t|/4^k)\ \ge\ \max(p_t,q_t).
\]
With \(\beta'=\sum w_tp_tq_ts_t\), Hölder with weights \(1/4,1/4,1/2\) gives \(1\le\sum w_tp_tq_t\le(\alpha_L\alpha_H)^{1/4}(\beta')^{1/2}\). Thus \(D'=-\log_2\beta'\le L\), and the optimal balanced exponent is again exactly \(n-a/4\). This version permits cells specifying no fixed agreement sites. For example, two balls of signed bias \(\xi\) around a common center guarantee at least \(\xi k\) agreements somewhere. Their exact union can save at most \(j(\xi)k+O(\log k)\). For small \(\xi\), this is quadratic in \(\xi\).

**Translations preserve the obstruction.** Put \(K=2^k\). In the independent plus/minus coordinates of §1, the difference set for fixed \(l,h\) contains a translate of a binary coordinate face. Its free plus sites are \(\overline{l\land h}\) and its free minus sites are \(l\lor h\). At an agreement keep one of the two available binary generators. At a mismatch keep both. Arbitrarily translate each pair's face modulo \(K\) in both coordinates. Compress each binary site toward zero, processing most significant to least significant in each coordinate. Compression preserves cardinality and inclusion. Given the lower bits, each free bit takes both values and a fixed bit has exactly one value determined by the lower carry. Previously compressed higher bits have identical fibers. Compression thus takes each translated face to its original zero-based face and lower-bounds the translated union by the union of zero-based faces.

Fix \(l\) again. Its \(k\) chosen axes are free in every zero-based face. On the opposite axes put the pattern \(h\oplus l\), supported on the mismatches. These \(K|B_t|\) points are distinct. Interchanging shores proves the same lower bound under arbitrary **pair-dependent** translates. For scalar shifts after packing \(d_1+Bd_2\bmod B^2\), the bound loses at most a factor six. Project the two base-\(B\) limbs to their low \(k\) bits. The low-limb addition can introduce only \(-1,0,1\) in the upper limb, so correcting the projection expands it at most threefold. The map from the plus/minus torus to the original digit torus is \((p,q)\mapsto(p+q,p-q)\), with kernel size two. Group translations by the coset of its image and sum the face bound across cosets. The common factor \(2^s\) is handled by grouping scalar shifts modulo \(2^s\) first. This proves \(D'\le L+\log_2 6\) even for independently recentered packed supports. The constant has no effect on the balanced exponent.

**Physical index.** On a contiguous common \(00\) or \(11\) run starting at digit site \(j\), use the ray \(I2^{s+j}(1+B)\) or \(I2^{s+j}(1-B)\) with radius \(2^r-1\). The constant on the negative-slope run cancels between shores. Partition the remaining sites into runs with two independent rays. Where supplied, divide the lower digit of a free run by \(q\), add \(h\) times the quotient to its upper ray, and add the centered residual of \(I(q-Bh)\bmod B^2\) times the shifted quotient radius to the noise. All these operations preserve every genuine difference. A constant run has one signed difference interval of length \(2^{r+1}-1\). Many isolated agreed sites can give \(3^r\) choices and higher lattice dimension. The ideal \(2^{-r}\) credit in the converse is particularly generous there.

The executable classifies a selected interval on each posting as all zero, all one or mixed. A singleton has two classes. Within each affine block it indexes by left class and the grid needed for the right class, sharing grids across identical merged-run patterns. For each grid, LLL-reduce the lattice with rows \((1,C_1,\ldots,C_j),2^c e_i\) after scaling columns by the noise and ray radii. Neighboring dyadic bins contain every genuine displacement. In fixed dimension the cofactor bound on the reduced basis puts each neighbor hit in a constant enlargement of the box. Splitting the target fiber by the two \(k\)-dimensional subspaces fixing opposite exteriors gives \(O^*(2^{n-k})\) base anchors including singular matrix halves. The index expands shared directions and verifies \(F(u+G)\) at each proposed pair. [Mask index](/home/Matthew/claude-code/mycelium/xsetseed/waves/xsetseed_astra_w22_corr_mask/mask.cpp) · [Lattice lifting and affine split](/home/Matthew/claude-code/mycelium/xsetseed/waves/xsetseed_astra_w3_lll/REPORT.md)

## 3. What the additive-energy bound proves

Let \(m\) be a power of two, \(E\) a fixed set of distinct residues, and \(V\) an interval of \(w\le m\) residues. Write \(L_0=w|E|\) and let \(N_j\) count ordered distinct pairs from \(E\) whose difference has valuation \(j\). If \(r_z\) counts representations of \(z\) in \(IE+V\), then the **exact** odd-multiplier mean is
\[
 \mathbb E_I\sum_z r_z(r_z-1)
 =\frac1m\sum_j N_j\,2^{j+2}(h_jw-2^jh_j^2)
 \le \frac{w^2|E|(|E|-1)}m,\qquad
 h_j=\left\lfloor\frac{w-1+2^j}{2^{j+1}}\right\rfloor .
\]
Odd multiplication distributes a difference uniformly on its valuation class. The positive attainable noise differences below \(w\) are the first \(h_j\) odd multiples of \(2^j\), with multiplicities \(w-d\) for both signs. Completing the square gives the inequality. Cauchy–Schwarz therefore gives, for \(H<L_0\),
\[
  \Pr_I(|IE+V|\le H)
  \le \frac Hm\,\frac{1-1/|E|}{1-H/L_0}.
\]

Use \(E=2^s\{d_1+Bd_2:(d_1,d_2)\in D(l,h)\}\bmod 2^c\). Packing is injective for \(2(2^k-1)<B\), as holds at the cuts here. At \(H=2^{c-7.5T}\), the mean \(L_0/H\) is \(2^{(1+\theta)k-22.5T+O(1)}\), where \(\theta=\log_2((9+\sqrt{13})/4)\). For **\(7.5<k/T<8.47142602\ldots\)** at fixed slack, all but an exponentially small fraction of mask pairs have \(L_0<H\) by Markov. For these masks the support fits the budget for **every** \(I\) by cardinality alone. Complementary masks have \(|E|=4^k\) and still trigger the obstruction. At full precision every physical triple has at most \(4^k\) witnesses, so \(L_0<H=2^{n-7.5T}\) for every mask pair throughout \(k\le10T+O(1)\).

A hypothetical zero-overhead, uniform-phase two-digit oracle would balance \(64-k/T\) and \(34+(1+\theta)k/T\) at **\(55.79428223\ldots T\)**. The actual cleared anchor has two zero windows. Restoring the full words changes the witness set and conditioning on their masks changes the phase law. For example, conditional on \(y_H-y_L=0\bmod N\), both masks equal zero with probability \(2^{-k}\), a factor \(2^k\) above their unconditional joint probability. End-to-end timing requires a reporter that accounts for both effects.

**Multiplier-adaptive grids.** Consider the favorable support charge \(\sum w_tp_tq_t |IE_t+V|/2^c\), where \(E_t\) is the independent two-limb envelope with its specified signed runs merged. A one-sided subset of \(E_t\), up to translation, has at least \(2^{2k-r_t}\) elements. At a constrained site select one binary digit and at every other site select both independently. Distinct choices give distinct packed residues. For cells with \(r_t>L+2\), \(q_t\le2^{-r_t}\) implies \(\sum w_tp_tq_t\le1/4\). Completeness gives total product area at least one. Thus any cover with support charge at most \(h\) has at least one shape with \(r_t\le L+2\) and normalized support at most \(4h/3\).

At time \((56.5-\epsilon)T\), the unary charge requires \(k\ge(7.5+\epsilon)T+L\). For that shape \(w|E_t|/2^c\ge2^{3k-r_t-30T+O(1)}\), exponentially above \(h=2^{-(7.5+\epsilon)T}\). The energy inequality gives multiplier fraction \(O(h)\) for each shape. A subexponential menu preserves this exponent even if the multiplier determines the cover, the short relations, and the reduced bases. In particular any \(o(k)\) signed contiguous runs have only \(2^{o(k)}\) possible patterns, by counting endpoints and signs. The same argument covers the clipped second copy for \(10T\le k<b\) with \(2k\) in the one-sided count replaced by \(k+(n-2b)\). The unrestricted true mask sets from the preceding paragraph can be much smaller. Together with Wave 21C's attaining family this gives the sharp limiting **\(7.5T\)** in the stated merged-envelope reporter. [Earlier attaining first-inverse family](/home/Matthew/claude-code/mycelium/xsetseed/waves/xsetseed_astra_w21_measure_bridge/REPORT.md)

**Preselected covers can have exponentially many exact supports.** Fix the cover and its packed digit translations independently of \(I\). Assign one unit of each edge's coverage among its incident cells, respecting the fractional weights. Let \(a_t\) be the assigned uniform edge mass, so \(\sum a_t=1\) and \(a_t\le w_tp_tq_t\). By the translated face bound, cells with \(|E_t|/4^k<2^{-L-2}/6\) have total assigned mass at most \(1/4\). For every other cell the energy premise holds with exponential slack as above. If the aggregate normalized support charge is at most \(h\), cells with normalized support above \(8h\) have assigned mass at most \(1/8\). Therefore mass at least \(5/8\) must have both large integer cardinality and modular support at most \(8h\). For each fixed eligible cell the odd-multiplier probability is \(O(h)\). Average using the fixed \(a_t\)'s to bound the fraction of qualifying multipliers by \(O(h)\), independently of the number of cells. The conclusion permits a subexponential menu of complete preselected covers and arbitrary per-cell basis reductions. Exponentially many support shapes chosen *after* observing \(I\) remain outside the energy argument.

## 4. Separated final-multiplier constructions

All positions and log-widths in this section are divided by \(T\). Integer rounding costs \(O(1)\) bits. Take \(d\) odd of height \(x\), \(c=64-k\), and raw digits of width \(x+u\) at the given starts. Each branch writes each digit as \(i+dz\). It posts its remainders \(i\), then retains one arithmetic ray of height \(u\) per unshifted quotient. Above \(37\), \(A_b^{-1}\) is the identity. Below \(37\), erase the downward copies of each variable product interval and the top hole. A product interval below \(54\) has one copy, and its part above \(54\) has a second copy. Guess the bounded carry exits at their boundaries.

For sound candidate counting, translate the full raw word by the signed error in each posted remainder. At product ends in ascending order, a bounded multiple of the boundary power of two realizes the guessed exit. Each fixed translation permutes the ambient full words. The number of possible remainder differences per raw digit has exponent \(x\) per branch. Restoring the actual digits then enlarges the same rays by a constant. The uniform-difference bound and fixed-dimensional reciprocal grid give the charges below. This construction uses the affine join or the equivalent projected-syndrome dictionary, both supporting singular halves. The hole dictionary in the three-band construction costs \(2^{2(k+3(u+x))T+O(1)}\), well below the reported times. [Aligned product and carry proof](/home/Matthew/claude-code/mycelium/xsetseed/waves/xsetseed_astra_w21_measure_bridge/REPORT.md) · [Asymmetric upper-band reporter](/home/Matthew/claude-code/mycelium/xsetseed/waves/xsetseed_astra_w19_jointbridge/REPORT.md)

| Raw geometry | Distinct \(K_2\) deficit | Unary | Candidates |
|---|---:|---:|---:|
| Two aligned bands, three separated product intervals | **2.98725** | **56.475** | 56.4748 |
| Three bands, highest product crosses \(54\) | **2.7112** | **56.475** | 56.4748 |
| Same three bands at one fifth of the perturbation | **2.54224** | **56.495** | 56.49496 |

**Aligned products.** Require \(dJ=A+2^tC\bmod 2^{c-s}\) with all bit exponents understood in actual bits. Use
\[
 (u,g,x,t,s,k)=(.1015,.0003,.0001,.104,53.6901,7.322).
\]
The raw starts are \(s,s+t\). Both \(A,C\) have height \(g\). Inside \(A\) use two independent dense digits of heights \(.00015,.00010\) with a gap \(.00005\). The three product blocks have width \(u+g\), start at \(s,s+t,s+2t\), and end strictly below \(54\). The charges are \(64-k-2u\) and \(34+3k+5u+3g+4x\). Precision is \(p=c-s=2.9879\), and actual free entropy is \(.00065\). For the full dense scalar of height \(t+g\) the previous scalar-window bound at saving \(\eta=.025\) requires \(p\ge2.5+7\eta+4x+3(t+g)=2.9883\), above this precision. The \(7\eta\) term follows from the old certificate's build and candidate weights \(5,2\).

If two descriptions give the same residue, cross multiplication and \(x+g<t,\ x+t+g<p\) isolate the integer equalities \(d'A=dA'\) and \(d'C=dC'\). Restrict to \(\gcd(d,A)=1\) and require full-height \(C\). The free low digit is longer than \(x\), so a constant fraction of odd numerator/denominator pairs is coprime. For instance summing common odd divisors \(j\ge3\) costs at most \(\sum_{j\ {\rm odd}\ge3}j^{-2}+o(1)<1\) with bounded interval-end errors. The denominator, both low digits and \(C\) therefore contribute the claimed distinct entropy. All higher \(J\) bits are free.

**Three bands crossing \(2b\).** Here the three numerator digits are packed into a single short scalar \(R\), with independently chosen dense widths \(.0008\) at offsets \(0,.0014,.0028\), yielding span \(g=.0036\). Take \(dJ=R\bmod 2^{c-s}\) and
\[
 (u,x,t,s,k)=(.038,.0004,.042,53.875,7.411).
\]
The three raw starts are \(s,s+t,s+2t\). Their disjoint product intervals each have width \(u+g=.0416\). The last ends at \(54.0006\), so the second downward copy adds precisely \(.0006\) to the rate bound. Unary and candidate charges are \(64-k-3u\) and \(34+3k+3u+3(u+g)+.0006+6x\). Precision is \(2.714\), and entropy is \(3(.0008)+.0004=.0028\). Since \(g+x<p\), cross multiplication is an integer equality. Primitivity of \((d,R)\) makes every chosen description distinct. Multiplying all displacements from \(54\) and \(7.5\), and all widths and steps, by \(\lambda\in(0,1]\) gives deficit \(2.5+.2112\lambda\) and time \(56.5-.025\lambda\). The fixed \(\lambda=1/5\) row has strictly positive widths in the growing regime. Both constructions can recognize a promised \(J\) by scanning the odd \(d\)'s and checking the digit slots, costing \(2^{xT+O(1)}\).

**Why extra upper bands hit a measure barrier.** Consider any fixed number of raw bands in \([37,c)\), different starts and widths on either shore, a common odd denominator of height \(x\), and arbitrary separated numerator slots. The following bound concerns the charge retaining unshifted quotients and pricing the two downward-copy levels geometrically. It also allows an additional ideal mask-cell credit from §2. Write \(L,D\) in \(T\)-units here. For side \(i\) let \(U_i\) be its effective quotient height, let \(U=\max_i U_i\), and write \(X=X_L+X_H\) for the two false-remainder charges. The common cap uses the larger top cut \(k\). At time \(56.5-\eta\), the two unary bounds imply
\[
                k+U\ge7.5+\eta+L .
\]
Take the side attaining \(U\). Let \(P\) be the number of variable pre-shift bit positions below \(c\), and \(H\) the number of those at or above \(54\). Odd multiplication injects all its distinct quotient assignments, hence \(P\ge U\) up to rounding and the fixed number of carry exits. The candidate bound on that side alone requires
\[
             3k+U+P+H+X-D\le22.5-\eta .
\]
For \(k\ge10\) with upper raw bands available, the clipped top contributes \(2k+10\) in place of \(3k\), already too expensive using \(D\le L\) and the unary bound. The two inequalities imply \(k<7.5\) and \(U_i>0\) on each shore, so \(X\ge2x\). If the maximizing side starts at or above \(54\), \(H=P\ge U\), again contradicting the two bounds. Its lowest raw start is therefore some \(s<54\).

Set that raw quotient to one, all other quotients, remainders and exterior digits to zero. This exposes \(dJ\bmod2^{c-s}\). Below the seam its numerator has at most \(54-s\) entropy. Above it the \(H\) variable bit positions and bounded carry choices give at most \(H+o(1)\). Thus the distinct multiplier deficit is at least \(10-k-H-x\). Adding twice the unary margin, the candidate margin and \(P-U\) gives the stronger fixed-time bound
\[
 \boxed{\quad \mathrm{deficit}\ \ge\ 2.5+3\eta+X-x+2L-D\ \ge\ 2.5+3\eta+x.\quad}
\]
This covers a subexponential menu of layouts and numerator-slot patterns. It includes three or more separated bands, crossing products, heterogeneous raw widths and the ideal common-sign cell credit. A chart that exploits relations *between* different downward copies, or uses the true mask set without this product-area charge, has a different cost. The construction with \(\lambda\downarrow0\) attains the limiting \(2.5\) from the strict side.

## 5. Reproduction and exact verification

Run with Python 3, a C++20 compiler, and GMP. The build reads the earlier affine split, scalar-band reporter, aligned-band reporter and integer LLL implementation. It places its binaries in this directory.

~~~sh
cd /home/Matthew/claude-code/mycelium/xsetseed/waves/xsetseed_astra_w22_corr_mask
set -eo pipefail
make -j4
python -B counts.py --width 3
python -B verify.py --widths 12 64
python -B counts.py | diff - counts.txt
python -B rates.py | diff - rates.txt
python -B verify.py --public
python -B verify.py | diff - verification.csv
~~~

| Reporter | Sorted-list matches | Oracle points | Full candidate checks |
|---|---:|---:|---:|
| Mask-run grid | 15/15 | 34,336,768 | 31,632,479 |
| Mask-run grid with a retained first-inverse relation | 15/15 | 34,336,768 | 27,203,342 |
| Aligned separated products | 15/15 | 41,938,944 | 37,871,616 |
| Three raw bands with a compact separated numerator | 15/15 | 34,336,768 | 33,812,481 |
| **Total** | **60/60** | **144,949,248** | **130,519,918** |
| Native 64-bit subset | 8/8 | 10,747,904 | 4,830,182 |

Each configuration covers every integer width \(12\)–\(24\) and two native sections. Small widths scan every seed forward. At native width the affine reporters exhaust the section via the opposite output, and the three-band reporter exhausts every allowed left output and tests right-section membership. Eight benchmark answer lists were empty. Sixteen further CLI checks used supplied full-rank matrices and compared complete sorted lists, including zero-stride full-domain and empty answers. The finite charts use integer-width bands that exercise carries, merged signs and the seam. The finely spaced fractional rate constructions are asymptotic, and the native sections are correctness checks. [Verification rows](/home/Matthew/claude-code/mycelium/xsetseed/waves/xsetseed_astra_w22_corr_mask/verification.csv) · [Instance constructors and independent controls](/home/Matthew/claude-code/mycelium/xsetseed/waves/xsetseed_astra_w22_corr_mask/verify.py)

For a supplied instance run `python -B solve.py input.json` or pipe JSON to `python -B solve.py -`. Fields are `chart`, `rows` (one pair of integer masks per observation), and integer `target`. A chart supplies `n,K1,K2,G`. The `mask` kind takes `top`, digit-relative singleton `positions` or `runs` of the form `[start,width]`, and an optional `relation=[q,h]`. The `aligned` kind takes `top,start,step,width,d,digits`. The `bands` kind takes `d,digits,sides` with each side giving its top cut and raw `[start,width]` bands. Numerator digits are `[offset,value]`. The program prints one seed per line in increasing order. [CLI and grid compiler](/home/Matthew/claude-code/mycelium/xsetseed/waves/xsetseed_astra_w22_corr_mask/solve.py)
