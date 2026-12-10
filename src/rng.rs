//! Exact Minecraft 1.21 Xoroshiro128++ & SplitMix64 RNG (scalar + GOLDEN-stride AVX-512 8-wide).

#[derive(Clone, Copy, Debug)]
pub struct ForkHash {
    pub lo: u64,
    pub hi: u64,
}

pub const XRSR_MIX1: u64 = 0xbf58476d1ce4e5b9;
pub const XRSR_MIX2: u64 = 0x94d049bb133111eb;
pub const XRSR_SILVER_RATIO: u64 = 0x6a09e667f3bcc909;
pub const XRSR_GOLDEN_RATIO: u64 = 0x9e3779b97f4a7c15;

pub const HASH_CONTINENTALNESS: ForkHash = ForkHash {
    lo: 0x83886c9d0ae3a662,
    hi: 0xafa638a61b42e8ad,
};
pub const HASH_CONTINENTALNESS_LARGE: ForkHash = ForkHash {
    lo: 0x9a3f51a113fce8dc,
    hi: 0xee2dbd157e5dcdad,
};
pub const HASH_TEMPERATURE: ForkHash = ForkHash {
    lo: 0x5c7e6b29735f0d7f,
    hi: 0xf7d86f1bbc734988,
};
pub const HASH_TEMPERATURE_LARGE: ForkHash = ForkHash {
    lo: 0x944b0073edf549db,
    hi: 0x4ff44347e9d22b96,
};
pub const HASH_VEGETATION: ForkHash = ForkHash {
    lo: 0x81bb4d22e8dc168e,
    hi: 0xf1c8b4bea16303cd,
};
pub const HASH_VEGETATION_LARGE: ForkHash = ForkHash {
    lo: 0x71b8ab943dbd5301,
    hi: 0xbb63ddcf39ff7a2b,
};
pub const HASH_EROSION: ForkHash = ForkHash {
    lo: 0xd02491e6058f6fd8,
    hi: 0x4792512c94c17a80,
};
pub const HASH_EROSION_LARGE: ForkHash = ForkHash {
    lo: 0x8c984b1f8702a951,
    hi: 0xead7b1f92bae535f,
};
pub const HASH_RIDGE: ForkHash = ForkHash {
    lo: 0xefc8ef4d36102b34,
    hi: 0x1beeeb324a0f24ea,
};
pub const HASH_OFFSET: ForkHash = ForkHash {
    lo: 0x080518cf6af25384,
    hi: 0x3f3dfb40a54febd5,
};
#[allow(dead_code)]
pub const HASH_CAVE_CHEESE: ForkHash = ForkHash {
    lo: 0xb159093bc7baaa50,
    hi: 0x53abc45424417c20,
};
#[allow(dead_code)]
pub const HASH_CAVE_LAYER: ForkHash = ForkHash {
    lo: 0x4dfe67be2ef51a83,
    hi: 0x5a4ae8c4423e7206,
};

// MD5 hashes for "octave_-12" through "octave_0" (index = octave + 12)
pub const HASH_OCTAVE: [ForkHash; 13] = [
    ForkHash { lo: 0xb198de63a8012672, hi: 0x7b84cad43ef7b5a8 }, // -12
    ForkHash { lo: 0x0fd787bfbc403ec3, hi: 0x74a4a31ca21b48b8 }, // -11
    ForkHash { lo: 0x36d326eed40efeb2, hi: 0x5be9ce18223c636a }, // -10
    ForkHash { lo: 0x082fe255f8be6631, hi: 0x4e96119e22dedc81 }, // -9
    ForkHash { lo: 0x0ef68ec68504005e, hi: 0x48b6bf93a2789640 }, // -8
    ForkHash { lo: 0xf11268128982754f, hi: 0x257a1d670430b0aa }, // -7
    ForkHash { lo: 0xe51c98ce7d1de664, hi: 0x5f9478a733040c45 }, // -6
    ForkHash { lo: 0x6d7b49e7e429850a, hi: 0x2e3063c622a24777 }, // -5
    ForkHash { lo: 0xbd90d5377ba1b762, hi: 0xc07317d419a7548d }, // -4
    ForkHash { lo: 0x53d39c6752dac858, hi: 0xbcd1c5a80ab65b3e }, // -3
    ForkHash { lo: 0xb4a24d7a84e7677b, hi: 0x023ff9668e89b5c4 }, // -2
    ForkHash { lo: 0xdffa22b534c5f608, hi: 0xb9b67517d3665ca9 }, // -1
    ForkHash { lo: 0xd50708086cef4d7c, hi: 0x6e1651ecc7f43309 }, //  0
];

#[inline(always)]
pub const fn mix64(mut a: u64) -> u64 {
    a = (a ^ (a >> 30)).wrapping_mul(XRSR_MIX1);
    a = (a ^ (a >> 27)).wrapping_mul(XRSR_MIX2);
    a ^ (a >> 31)
}

#[derive(Clone, Copy, Debug)]
pub struct Xrsr {
    pub lo: u64,
    pub hi: u64,
}

impl Xrsr {
    #[inline(always)]
    pub const fn from_parts(mut lo: u64, mut hi: u64) -> Self {
        if (lo | hi) == 0 {
            lo = (-7046029254386353131i64) as u64;
            hi = 7640891576956012809u64;
        }
        Self { lo, hi }
    }

    #[inline(always)]
    pub const fn from_seed(seed: u64) -> Self {
        let s = seed ^ XRSR_SILVER_RATIO;
        let lo = mix64(s);
        let hi = mix64(s.wrapping_add(XRSR_GOLDEN_RATIO));
        Self::from_parts(lo, hi)
    }

    #[inline(always)]
    pub const fn next_u64(&mut self) -> u64 {
        let l = self.lo;
        let mut h = self.hi;
        let r = l.wrapping_add(h).rotate_left(17).wrapping_add(l);
        h ^= l;
        self.lo = l.rotate_left(49) ^ h ^ (h << 21);
        self.hi = h.rotate_left(28);
        r
    }

    #[inline(always)]
    pub fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }

    #[inline(always)]
    pub fn next_int_bound(&mut self, bound: u32) -> u32 {
        let b = bound as u64;
        let mut l = self.next_u32() as u64;
        let mut m = l * b;
        let mut n = m & 0xFFFF_FFFF;
        if n < b {
            let j = (!bound).wrapping_add(1) % bound;
            while n < j as u64 {
                l = self.next_u32() as u64;
                m = l * b;
                n = m & 0xFFFF_FFFF;
            }
        }
        (m >> 32) as u32
    }

    #[inline(always)]
    pub fn next_double(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * 1.1102230246251565e-16
    }

    #[inline(always)]
    pub fn fork(&mut self) -> ForkHash {
        let lo = self.next_u64();
        let hi = self.next_u64();
        ForkHash { lo, hi }
    }

    #[inline(always)]
    pub const fn from_fork(fork: ForkHash, hash: ForkHash) -> Self {
        Self::from_parts(fork.lo ^ hash.lo, fork.hi ^ hash.hi)
    }
}

/// Fast seed -> (noise_a_fork, noise_b_fork) for continentalness.
#[inline(always)]
pub fn seed_to_cont_forks(seed: u64, large: bool) -> (ForkHash, ForkHash) {
    let s = seed ^ XRSR_SILVER_RATIO;
    let l = mix64(s);
    let h = mix64(s.wrapping_add(XRSR_GOLDEN_RATIO));

    let r1 = l.wrapping_add(h).rotate_left(17).wrapping_add(l);
    let h1 = h ^ l;
    let l2 = l.rotate_left(49) ^ h1 ^ (h1 << 21);
    let h2 = h1.rotate_left(28);
    let r2 = l2.wrapping_add(h2).rotate_left(17).wrapping_add(l2);

    let ch = if large { HASH_CONTINENTALNESS_LARGE } else { HASH_CONTINENTALNESS };
    let mut nr = Xrsr::from_parts(r1 ^ ch.lo, r2 ^ ch.hi);
    let fa = nr.fork();
    let fb = nr.fork();
    (fa, fb)
}

/// Pre-stepped hash for direct `yo` extraction (skips the 1st Xoroshiro step used for `xo`).
#[inline(always)]
pub const fn step_fork_state(f: ForkHash) -> ForkHash {
    let l = f.lo;
    let h = f.hi ^ l;
    ForkHash {
        lo: l.rotate_left(49) ^ h ^ (h << 21),
        hi: h.rotate_left(28),
    }
}

/// Builds an exact 8 KiB (64 x 32 x 32 bit) Stage-0 lookup table indexed by:
///   a = (L >> 50) & 63, b = (L >> 34) & 31, c = (H >> 34) & 31 = (hxa >> 6) & 31.
/// Jointly bounds any slice of `(stepped_hash, weight, target_mod1)` octaves (up to 8 active)
/// over the exact 5-bit coupled shared-bit offsets (`L49, L33, H33, L32, H32`) with 0 false
/// negatives across the ellipsoid `sum_k w_k * d(yo_k, target_k)^2 <= q_max`.
pub fn build_stage0_lut_n(octaves: &[(ForkHash, f32, f32)], q_max: f32) -> [u32; 2048] {
    let qm = q_max as f64;
    let mut active = [(ForkHash { lo: 0, hi: 0 }, 0.0f64, 0.0f64); 8];
    let mut k_cnt = 0usize;
    for &(h, w, t) in octaves {
        if w > 0.0 && k_cnt < 8 {
            active[k_cnt] = (h, w as f64, (t as f64).rem_euclid(1.0));
            k_cnt += 1;
        }
    }
    if k_cnt == 0 {
        return [!0u32; 2048];
    }

    let mut min_dist_128 = [[0.0f64; 128]; 8];
    let mut ha = [0usize; 8];
    let mut hb = [0usize; 8];
    let mut hc = [0usize; 8];
    let mut hl49 = [0usize; 8];
    let mut hl33 = [0usize; 8];
    let mut hh33 = [0usize; 8];
    let mut hl32 = [0usize; 8];
    let mut hh32 = [0usize; 8];

    for k in 0..k_cnt {
        let (h, _, tgt) = active[k];
        ha[k] = ((h.lo >> 50) & 63) as usize;
        hb[k] = ((h.lo >> 34) & 31) as usize;
        hc[k] = ((h.hi >> 34) & 31) as usize;
        hl49[k] = ((h.lo >> 49) & 1) as usize;
        hl33[k] = ((h.lo >> 33) & 1) as usize;
        hh33[k] = ((h.hi >> 33) & 1) as usize;
        hl32[k] = ((h.lo >> 32) & 1) as usize;
        hh32[k] = ((h.hi >> 32) & 1) as usize;
        for base in 0..128usize {
            let mut best = 1.0f64;
            for off in 0..3usize {
                let bin = (base + off) & 127;
                let lo = bin as f64 / 128.0;
                let hi = (bin + 1) as f64 / 128.0;
                let d = if lo <= tgt && tgt <= hi {
                    0.0
                } else {
                    let d_lo = (lo - tgt).abs();
                    let d_hi = (hi - tgt).abs();
                    d_lo.min(1.0 - d_lo).min(d_hi.min(1.0 - d_hi))
                };
                if d < best {
                    best = d;
                    if best == 0.0 {
                        break;
                    }
                }
            }
            min_dist_128[k][base] = best;
        }
    }

    let mut offs: Vec<[usize; 8]> = Vec::with_capacity(32);
    for bits in 0..32usize {
        let l49 = (bits >> 4) & 1;
        let l33 = (bits >> 3) & 1;
        let h33 = (bits >> 2) & 1;
        let l32 = (bits >> 1) & 1;
        let h32 = bits & 1;
        let mut tuple = [0usize; 8];
        for k in 0..k_cnt {
            tuple[k] = (l49 ^ hl49[k])
                + (((l33 ^ hl33[k]) + (h33 ^ hh33[k])) << 1)
                + (l32 ^ hl32[k])
                + (h32 ^ hh32[k]);
        }
        if !offs.contains(&tuple) {
            offs.push(tuple);
        }
    }

    let mut lut = [0u32; 2048];
    let mut a_s = [0usize; 8];
    let mut ab_s = [0usize; 8];
    let mut bs = [0usize; 8];
    for a in 0..64usize {
        for k in 0..k_cnt {
            a_s[k] = (a ^ ha[k]) << 1;
        }
        for b in 0..32usize {
            for k in 0..k_cnt {
                ab_s[k] = a_s[k] + ((b ^ hb[k]) << 2);
            }
            let mut word = 0u32;
            for c in 0..32usize {
                for k in 0..k_cnt {
                    bs[k] = ab_s[k] + ((c ^ hc[k]) << 2);
                }
                let mut ok = false;
                'off: for o in &offs {
                    let mut q = 0.0f64;
                    for k in 0..k_cnt {
                        let d = min_dist_128[k][(bs[k] + o[k]) & 127];
                        q += active[k].1 * d * d;
                        if q > qm {
                            continue 'off;
                        }
                    }
                    ok = true;
                    break;
                }
                if ok {
                    word |= 1u32 << c;
                }
            }
            lut[(a << 5) | b] = word;
        }
    }
    lut
}

/// 3-octave convenience wrapper around [`build_stage0_lut_n`].
pub fn build_stage0_lut_targets(hs: [ForkHash; 3], ws: [f32; 3], targets: [f32; 3], q_max: f32) -> [u32; 2048] {
    build_stage0_lut_n(
        &[
            (hs[0], ws[0], targets[0]),
            (hs[1], ws[1], targets[1]),
            (hs[2], ws[2], targets[2]),
        ],
        q_max,
    )
}

/// Builds an exact 8 KiB Stage-0 lookup table for Extreme (`flat=false`, `yo ≈ 0.5`) or MidBandFlat (`flat=true`, `yo ≈ 0`).
pub fn build_stage0_lut(hs: [ForkHash; 3], ws: [f32; 3], q_max: f32, flat: bool) -> [u32; 2048] {
    let t = if flat { 0.0 } else { 0.5 };
    build_stage0_lut_targets(hs, ws, [t, t, t], q_max)
}

/// Estimates the true Stage-0 pass rate `P(q_a + q_b < q_max)` for a 2-octave gate,
/// capturing Xoroshiro's bitwise correlation between `(hs[0], hs[1])` (which shifts real pass
/// rates by 0.1x-50x relative to the independent-uniform 4D ellipsoid formula).
///
/// Samples `q_a` uniformly inside the exact 65,536-bit Stage-0 LUT (stratified across all
/// passing cells when `<= 16,384` cells pass) and convolves the resulting 1D histogram with
/// itself (`q_a` and `q_b` are independent Xoroshiro forks). Accurate to ~2-3% in <0.2 ms.
pub fn estimate_stage0_pass_rate(hs: [ForkHash; 2], ws: [f32; 2], q_max: f32, flat: bool) -> f64 {
    let qm = q_max as f64;
    if !(qm.is_finite() && qm > 0.0) {
        return 0.0;
    }
    let lut_ws = if flat { [1.0, 1.0, 0.0] } else { [ws[0], ws[1], 0.0] };
    let lut = build_stage0_lut([hs[0], hs[1], hs[0]], lut_ws, q_max, flat);

    let mut cells: Vec<(u64, u64, u64)> = Vec::with_capacity(2048);
    for a in 0..64usize {
        for b in 0..32usize {
            let mut word = lut[(a << 5) | b];
            while word != 0 {
                let c = word.trailing_zeros() as u64;
                word &= word - 1;
                cells.push((a as u64, b as u64, c));
            }
        }
    }
    if cells.is_empty() {
        return 0.0;
    }

    const TARGET_N: usize = 16_384;
    const B: usize = 128;
    const MASK_LO: u64 = !((63u64 << 50) | (31u64 << 34));
    const MASK_HI: u64 = !(31u64 << 34);

    let n_cells = cells.len();
    let per_cell = TARGET_N / n_cells;
    let n_samples = if per_cell >= 1 { per_cell * n_cells } else { TARGET_N };
    let mut bins = [0u32; B];
    let inv_qm = B as f32 / q_max;
    for i in 0..n_samples {
        let (a, b, c) = if per_cell >= 1 {
            cells[i / per_cell]
        } else {
            cells[(mix64((i as u64).wrapping_mul(XRSR_GOLDEN_RATIO) ^ 0x517cc1b727220a95) as usize) % n_cells]
        };
        let r_lo = mix64((i as u64).wrapping_add(1).wrapping_mul(XRSR_GOLDEN_RATIO));
        let r_hi = mix64(r_lo.wrapping_add(XRSR_SILVER_RATIO));
        let fork = ForkHash {
            lo: (r_lo & MASK_LO) | (a << 50) | (b << 34),
            hi: (r_hi & MASK_HI) | (c << 34),
        };
        let y0 = octave_yo_mod1_direct(fork, hs[0]);
        let y1 = octave_yo_mod1_direct(fork, hs[1]);
        let qa = if flat {
            let d0 = y0.min(1.0 - y0);
            let d1 = y1.min(1.0 - y1);
            d0 * d0 + d1 * d1
        } else {
            let d0 = y0 - 0.5;
            let d1 = y1 - 0.5;
            ws[0] * d0 * d0 + ws[1] * d1 * d1
        };
        if qa < q_max {
            let bi = ((qa * inv_qm) as usize).min(B - 1);
            bins[bi] += 1;
        }
    }

    // Exact discrete self-convolution P(q_a + q_b < q_max) on the B-bin histogram.
    let scale = (n_cells as f64 / 65_536.0) / n_samples as f64;
    let mut p_pass = 0.0f64;
    let mut prefix = 0.0f64;
    for i in (0..B).rev() {
        let pi = bins[i] as f64 * scale;
        let diag = bins[B - 1 - i] as f64 * scale;
        p_pass += pi * (prefix + 0.5 * diag);
        prefix += diag;
    }
    if p_pass > 0.0 {
        return p_pass.min(1.0);
    }
    // Extreme tiny-q fallback (0 hits in 16,384 LUT samples): analytic 4D ellipsoid volume.
    let pi = std::f64::consts::PI;
    if flat {
        let r = qm.sqrt().min(0.5);
        (0.5 * pi * pi * qm * qm).min((2.0 * r).powi(4)).min(1.0)
    } else {
        let (w0, w1) = ((ws[0] as f64).max(1e-4), (ws[1] as f64).max(1e-4));
        (0.5 * pi * pi * qm * qm / (w0 * w1))
            .min((pi * (qm / w0)).min(1.0) * (pi * (qm / w1)).min(1.0))
            .min(1.0)
    }
}

#[inline(always)]
pub const fn octave_yo_mod1_direct(stepped_noise_fork: ForkHash, stepped_oct_hash: ForkHash) -> f32 {
    let l = stepped_noise_fork.lo ^ stepped_oct_hash.lo;
    let h = stepped_noise_fork.hi ^ stepped_oct_hash.hi;
    let r = l.wrapping_add(h).rotate_left(17).wrapping_add(l);
    (((r >> 32) & 0xFF_FFFF) as f32) * 5.9604645e-8f32
}

/// L2 crunchiness weights (for d = fy - 0.5, the exact fade-weighted vertical distance is
/// 0.5 - (15/4)d^2 + 10d^4 - 12d^6, so leading-order variance loss is quadratic in d).
pub const W_L2_0: f32 = 0.35;
pub const W_L2_1: f32 = 0.11;
pub const W_L2_2: f32 = 0.04;

/// Computes the exact L2 crunchiness score `q` for a seed (the GPU contracts it into FMAs: <= 3.3e-7 relative).
#[inline(always)]
pub fn seed_l2_score(seed: u64, large: bool) -> f32 {
    let base_idx = if large { 1usize } else { 3usize };
    let h0 = step_fork_state(HASH_OCTAVE[base_idx]);
    let h1 = step_fork_state(HASH_OCTAVE[base_idx + 1]);
    let h2 = step_fork_state(HASH_OCTAVE[base_idx + 2]);

    let s = seed ^ XRSR_SILVER_RATIO;
    let l = mix64(s);
    let h = mix64(s.wrapping_add(XRSR_GOLDEN_RATIO));

    let r1 = l.wrapping_add(h).rotate_left(17).wrapping_add(l);
    let hx = h ^ l;
    let l2 = l.rotate_left(49) ^ hx ^ (hx << 21);
    let h2s = hx.rotate_left(28);
    let r2 = l2.wrapping_add(h2s).rotate_left(17).wrapping_add(l2);

    let ch = if large { HASH_CONTINENTALNESS_LARGE } else { HASH_CONTINENTALNESS };
    let mut nr = Xrsr { lo: r1 ^ ch.lo, hi: r2 ^ ch.hi };
    let fa_s = step_fork_state(nr.fork());
    let fb_s = step_fork_state(nr.fork());

    let d0a = octave_yo_mod1_direct(fa_s, h0) - 0.5;
    let d1a = octave_yo_mod1_direct(fa_s, h1) - 0.5;
    let d2a = octave_yo_mod1_direct(fa_s, h2) - 0.5;
    let qa = W_L2_0 * d0a * d0a + W_L2_1 * d1a * d1a + W_L2_2 * d2a * d2a;

    let d0b = octave_yo_mod1_direct(fb_s, h0) - 0.5;
    let d1b = octave_yo_mod1_direct(fb_s, h1) - 0.5;
    let d2b = octave_yo_mod1_direct(fb_s, h2) - 0.5;
    let qb = W_L2_0 * d0b * d0b + W_L2_1 * d1b * d1b + W_L2_2 * d2b * d2b;
    qa + qb
}

/// Completes the exact L2 check from already-computed `(fa_s, nr2)` without reconstructing `mix64`!
#[inline(always)]
fn finish_l2_from_state(
    fa_s: ForkHash,
    nr2_lo: u64,
    nr2_hi: u64,
    h0: ForkHash,
    h1: ForkHash,
    h2: ForkHash,
    q_max: f32,
) -> bool {
    let d0a = octave_yo_mod1_direct(fa_s, h0) - 0.5;
    let d1a = octave_yo_mod1_direct(fa_s, h1) - 0.5;
    let d2a = octave_yo_mod1_direct(fa_s, h2) - 0.5;
    let qa = W_L2_0 * d0a * d0a + W_L2_1 * d1a * d1a + W_L2_2 * d2a * d2a;
    if qa >= q_max {
        return false;
    }

    // Advance nr2 once (skipping fa_hi's state update that AVX-512 omitted), then fork B
    let mut nr = Xrsr { lo: nr2_lo, hi: nr2_hi };
    let _ = nr.next_u64(); // advances past fa_hi
    let fb_lo = nr.next_u64();
    let fb_hi = nr.lo.wrapping_add(nr.hi).rotate_left(17).wrapping_add(nr.lo);
    let fb_s = step_fork_state(ForkHash { lo: fb_lo, hi: fb_hi });

    let d0b = octave_yo_mod1_direct(fb_s, h0) - 0.5;
    let d1b = octave_yo_mod1_direct(fb_s, h1) - 0.5;
    let d2b = octave_yo_mod1_direct(fb_s, h2) - 0.5;
    let qb = W_L2_0 * d0b * d0b + W_L2_1 * d1b * d1b + W_L2_2 * d2b * d2b;
    (qa + qb) < q_max
}

/// Scalar L2 crunchiness check (A-side first — prunes 98.6% before touching the B fork).
#[inline(always)]
pub fn check_seed_l2_scalar(seed: u64, large: bool, q_max: f32) -> bool {
    let base_idx = if large { 1usize } else { 3usize };
    let h0 = step_fork_state(HASH_OCTAVE[base_idx]);
    let h1 = step_fork_state(HASH_OCTAVE[base_idx + 1]);
    let h2 = step_fork_state(HASH_OCTAVE[base_idx + 2]);

    let s = seed ^ XRSR_SILVER_RATIO;
    let l = mix64(s);
    let h = mix64(s.wrapping_add(XRSR_GOLDEN_RATIO));

    let r1 = l.wrapping_add(h).rotate_left(17).wrapping_add(l);
    let hx = h ^ l;
    let l2 = l.rotate_left(49) ^ hx ^ (hx << 21);
    let h2s = hx.rotate_left(28);
    let r2 = l2.wrapping_add(h2s).rotate_left(17).wrapping_add(l2);

    let ch = if large { HASH_CONTINENTALNESS_LARGE } else { HASH_CONTINENTALNESS };
    let mut nr = Xrsr { lo: r1 ^ ch.lo, hi: r2 ^ ch.hi };
    let fa_lo = nr.next_u64();
    let nr2_lo = nr.lo;
    let nr2_hi = nr.hi;
    let fa_hi = nr2_lo.wrapping_add(nr2_hi).rotate_left(17).wrapping_add(nr2_lo);
    let fa_s = step_fork_state(ForkHash { lo: fa_lo, hi: fa_hi });

    finish_l2_from_state(fa_s, nr2_lo, nr2_hi, h0, h1, h2, q_max)
}

/// GOLDEN-stride AVX-512 8-wide seed crunchiness filter (Zen 4 `vpmullq` + `vprolq`).
/// Carries `(fas, nr2)` directly into the finish path without re-running `mix64`!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
pub unsafe fn filter_seeds_l2_avx512_golden(
    s0: u64,
    count: u64,
    large: bool,
    q_max: f32,
    out: &mut Vec<u64>,
) {
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn mix64_v(mut a: __m512i, m1: __m512i, m2: __m512i) -> __m512i {
        a = _mm512_mullo_epi64(_mm512_xor_si512(a, _mm512_srli_epi64::<30>(a)), m1);
        a = _mm512_mullo_epi64(_mm512_xor_si512(a, _mm512_srli_epi64::<27>(a)), m2);
        _mm512_xor_si512(a, _mm512_srli_epi64::<31>(a))
    }

    #[inline(always)]
    unsafe fn xrsr_step(l: __m512i, h: __m512i) -> (__m512i, __m512i, __m512i) {
        let sum = _mm512_add_epi64(l, h);
        let r = _mm512_add_epi64(_mm512_rol_epi64::<17>(sum), l);
        let hx = _mm512_xor_si512(h, l);
        let l_next = _mm512_xor_si512(
            _mm512_xor_si512(_mm512_rol_epi64::<49>(l), hx),
            _mm512_slli_epi64::<21>(hx),
        );
        let h_next = _mm512_rol_epi64::<28>(hx);
        (r, l_next, h_next)
    }

    #[inline(always)]
    unsafe fn xrsr_advance_only(l: __m512i, h: __m512i) -> (__m512i, __m512i) {
        let hx = _mm512_xor_si512(h, l);
        let l_next = _mm512_xor_si512(
            _mm512_xor_si512(_mm512_rol_epi64::<49>(l), hx),
            _mm512_slli_epi64::<21>(hx),
        );
        let h_next = _mm512_rol_epi64::<28>(hx);
        (l_next, h_next)
    }

    #[inline(always)]
    unsafe fn xrsr_out_only(l: __m512i, h: __m512i) -> __m512i {
        _mm512_add_epi64(_mm512_rol_epi64::<17>(_mm512_add_epi64(l, h)), l)
    }

    let base_idx = if large { 1usize } else { 3usize };
    let h0 = step_fork_state(HASH_OCTAVE[base_idx]);
    let h1 = step_fork_state(HASH_OCTAVE[base_idx + 1]);
    let h2 = step_fork_state(HASH_OCTAVE[base_idx + 2]);
    let ch = if large { HASH_CONTINENTALNESS_LARGE } else { HASH_CONTINENTALNESS };

    let v_golden = _mm512_set1_epi64(XRSR_GOLDEN_RATIO as i64);
    let v_mix1 = _mm512_set1_epi64(XRSR_MIX1 as i64);
    let v_mix2 = _mm512_set1_epi64(XRSR_MIX2 as i64);
    let v_ch_lo = _mm512_set1_epi64(ch.lo as i64);
    let v_ch_hi = _mm512_set1_epi64(ch.hi as i64);
    let v_h0_lo = _mm512_set1_epi64(h0.lo as i64);
    let v_h0_hi = _mm512_set1_epi64(h0.hi as i64);
    let v_h1_lo = _mm512_set1_epi64(h1.lo as i64);
    let v_h1_hi = _mm512_set1_epi64(h1.hi as i64);
    let v_mask24 = _mm512_set1_epi64(0xFF_FFFF);

    let max_d0 = ((q_max / W_L2_0).sqrt() * 16777216.0).ceil() as i64 + 1;
    let max_d1 = ((q_max / W_L2_1).sqrt() * 16777216.0).ceil() as i64 + 1;
    // Strict `lo < y < hi` bounds; -1 keeps y = 0 (d = -0.5) once q_max admits the full range.
    let lo0 = _mm512_set1_epi64((0x80_0000 - max_d0).max(-1));
    let hi0 = _mm512_set1_epi64((0x80_0000 + max_d0).min(0x100_0000));
    let lo1 = _mm512_set1_epi64((0x80_0000 - max_d1).max(-1));
    let hi1 = _mm512_set1_epi64((0x80_0000 + max_d1).min(0x100_0000));

    const CHAIN_LEN: u64 = 32;
    let lane_stride = CHAIN_LEN.wrapping_mul(XRSR_GOLDEN_RATIO);
    let v_lane_init = _mm512_set_epi64(
        lane_stride.wrapping_mul(7) as i64,
        lane_stride.wrapping_mul(6) as i64,
        lane_stride.wrapping_mul(5) as i64,
        lane_stride.wrapping_mul(4) as i64,
        lane_stride.wrapping_mul(3) as i64,
        lane_stride.wrapping_mul(2) as i64,
        lane_stride as i64,
        0,
    );

    let mut done = 0u64;
    while done + 8 * CHAIN_LEN <= count {
        let s_chunk = s0.wrapping_add(done.wrapping_mul(XRSR_GOLDEN_RATIO));
        let mut v_s = _mm512_add_epi64(_mm512_set1_epi64(s_chunk as i64), v_lane_init);
        let mut v_l = mix64_v(v_s, v_mix1, v_mix2);

        for _ in 0..CHAIN_LEN {
            let v_s_cur = v_s;
            v_s = _mm512_add_epi64(v_s, v_golden);
            let v_h = mix64_v(v_s, v_mix1, v_mix2);
            let lc = v_l;
            v_l = v_h;

            let (r1, s2_lo, s2_hi) = xrsr_step(lc, v_h);
            let r2 = xrsr_out_only(s2_lo, s2_hi);

            let nr_lo = _mm512_xor_si512(r1, v_ch_lo);
            let nr_hi = _mm512_xor_si512(r2, v_ch_hi);

            let (fa_lo, nr2_lo, nr2_hi) = xrsr_step(nr_lo, nr_hi);
            let fa_hi = xrsr_out_only(nr2_lo, nr2_hi);
            let (fas_lo, fas_hi) = xrsr_advance_only(fa_lo, fa_hi);

            let r_0a = xrsr_out_only(
                _mm512_xor_si512(fas_lo, v_h0_lo),
                _mm512_xor_si512(fas_hi, v_h0_hi),
            );
            let y0a = _mm512_and_si512(_mm512_srli_epi64::<32>(r_0a), v_mask24);
            let mut mask = _mm512_cmpgt_epi64_mask(y0a, lo0) & _mm512_cmplt_epi64_mask(y0a, hi0);

            if mask != 0 {
                let r_1a = xrsr_out_only(
                    _mm512_xor_si512(fas_lo, v_h1_lo),
                    _mm512_xor_si512(fas_hi, v_h1_hi),
                );
                let y1a = _mm512_and_si512(_mm512_srli_epi64::<32>(r_1a), v_mask24);
                mask &= _mm512_cmpgt_epi64_mask(y1a, lo1) & _mm512_cmplt_epi64_mask(y1a, hi1);

                if mask != 0 {
                    // Carry already-computed (fas, nr2) state directly — zero mix64 recomputation!
                    let mut s_arr = [0u64; 8];
                    let mut flo = [0u64; 8];
                    let mut fhi = [0u64; 8];
                    let mut nlo = [0u64; 8];
                    let mut nhi = [0u64; 8];
                    _mm512_storeu_si512(s_arr.as_mut_ptr() as *mut __m512i, v_s_cur);
                    _mm512_storeu_si512(flo.as_mut_ptr() as *mut __m512i, fas_lo);
                    _mm512_storeu_si512(fhi.as_mut_ptr() as *mut __m512i, fas_hi);
                    _mm512_storeu_si512(nlo.as_mut_ptr() as *mut __m512i, nr2_lo);
                    _mm512_storeu_si512(nhi.as_mut_ptr() as *mut __m512i, nr2_hi);
                    while mask != 0 {
                        let lane = mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        if finish_l2_from_state(
                            ForkHash { lo: flo[lane], hi: fhi[lane] },
                            nlo[lane],
                            nhi[lane],
                            h0,
                            h1,
                            h2,
                            q_max,
                        ) {
                            out.push(s_arr[lane] ^ XRSR_SILVER_RATIO);
                        }
                    }
                }
            }
        }
        done += 8 * CHAIN_LEN;
    }

    while done < count {
        let s = s0.wrapping_add(done.wrapping_mul(XRSR_GOLDEN_RATIO));
        let cand = s ^ XRSR_SILVER_RATIO;
        if check_seed_l2_scalar(cand, large, q_max) {
            out.push(cand);
        }
        done += 1;
    }
}


/// ULB-fitted quadratic phase weights (xu-shawn 7,457-island fit: exp(-257.3 d0^2 - 47.4 d1^2 - 7.5 d2^2)).
/// Recall on all 40 official ULB leaderboard records: 40/40 (100%) below Q = 1.50 (max = 1.35).
pub const W_ULB_0: f32 = 257.3;
pub const W_ULB_1: f32 = 47.4;
pub const W_ULB_2: f32 = 7.5;
