//! Exact Minecraft 1.21 ImprovedNoise & DoublePerlinNoise:
//! - Exact Bernstein polynomial Perlin bound (|P| < 1.036354) for zero-loss early-exit in exact 1:4 verification
//! - Fixed-Y affine corner reduction + 16-wide AVX-512 row sampler for CPU A/B basin grids.

use crate::rng::{ForkHash, Xrsr, HASH_CONTINENTALNESS, HASH_CONTINENTALNESS_LARGE, HASH_OCTAVE, HASH_OFFSET};

pub const INPUT_FACTOR_B: f64 = 337.0 / 331.0;

pub const CONT_AMPLITUDES: [f64; 9] = [1.0, 1.0, 2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0];
pub const CONT_ROOT_VALUE_FACTOR: f64 = 0.16666666666666666 / (0.1 * (1.0 + 1.0 / 9.0)); // = 1.5
pub const SHIFT_ROOT_VALUE_FACTOR: f64 = 0.16666666666666666 / (0.1 * (1.0 + 1.0 / 3.0)); // = 1.25

/// Exact Bernstein polynomial upper bound on |samplePerlin(x, y, z)| is |P| < 1.036354.
/// Combined magnitude of continentalness octaves 5A..8A + 5B..8B:
/// 2 * (256/511 * 1.5) * (1/32 + 1/64 + 1/128 + 1/256) * 1.036354 = 0.0912640 < 0.091265.
pub const TAIL_BOUND_5_8: f64 = 0.091265;

/// Exact upper bound on the combined magnitude of continentalness octaves 3A..8A + 3B..8B:
/// 2 * (256/511 * 1.5) * (2/8 + 2/16 + 15/256) * 1.036354 = 0.675354 < 0.675356.
pub const TAIL_BOUND_3_8: f64 = 0.675356;

/// Exact 4x4 quart tile certificate margins (zero approximation!):
/// - Max biome shift |px - qx|, |pz - qz| <= 4 * (7/3) * 1.036354 = 9.6727 quarts
/// - Max L_inf distance from 4x4 center (qx0+1.5, qz0+1.5) = 1.5 -> H = 11.1727 quarts
/// - Upper bound sup_{x,y,z,g} (|dP/dx| + |dP/dz|) <= 6.65 (true sup ~4.511 by refined grid search)
/// - Octaves 0..3 (A+B): 6.65 * 11.1727 * 0.00444304 + 0.28593 = 0.61604 < 0.617
/// - Octaves 0..4 (A+B): 6.65 * 11.1727 * 0.00592405 + 0.09127 = 0.53142 < 0.533.
pub const TILE_4X4_BOUND_0_3: f64 = 0.617;
pub const TILE_4X4_BOUND_0_4: f64 = 0.533;

#[repr(align(64))]
struct Aligned8([f64; 8]);

static GRAD_X_LO_F64: Aligned8 = Aligned8([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0]);
static GRAD_X_HI_F64: Aligned8 = Aligned8([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0]);
static GRAD_Y_LO_F64: Aligned8 = Aligned8([1.0, 1.0, -1.0, -1.0, 0.0, 0.0, 0.0, 0.0]);
static GRAD_Y_HI_F64: Aligned8 = Aligned8([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0]);
static GRAD_Z_LO_F64: Aligned8 = Aligned8([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, -1.0, -1.0]);
static GRAD_Z_HI_F64: Aligned8 = Aligned8([1.0, 1.0, -1.0, -1.0, 0.0, 1.0, 0.0, -1.0]);

pub const GRAD_X: [f32; 16] = [
    1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0,
];
pub const GRAD_Y: [f32; 16] = [
    1.0, 1.0, -1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0,
];
pub const GRAD_Z: [f32; 16] = [
    0.0, 0.0, 0.0, 0.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 0.0, 1.0, 0.0, -1.0,
];

#[inline(always)]
pub fn smoothstep_f64(t: f64) -> f64 {
    t * t * t * t.mul_add(t.mul_add(6.0, -15.0), 10.0)
}

#[inline(always)]
pub fn smoothstep_f32(t: f32) -> f32 {
    t * t * t * t.mul_add(t.mul_add(6.0, -15.0), 10.0)
}

/// Pure-XMM exact Perlin gradient dot product (scalar fallback when AVX-512 is unavailable).
#[inline(always)]
pub fn grad_dot_f64(h: u8, x: f64, y: f64, z: f64) -> f64 {
    match h & 15 {
        0 => x + y,
        1 => -x + y,
        2 => x - y,
        3 => -x - y,
        4 => x + z,
        5 => -x + z,
        6 => x - z,
        7 => -x - z,
        8 => y + z,
        9 => -y + z,
        10 => y - z,
        11 => -y - z,
        12 => y + x,
        13 => -y + z,
        14 => y - x,
        _ => -y - z,
    }
}

#[inline(always)]
pub fn grad_dot_f32(h: u8, x: f32, y: f32, z: f32) -> f32 {
    match h & 15 {
        0 => x + y,
        1 => -x + y,
        2 => x - y,
        3 => -x - y,
        4 => x + z,
        5 => -x + z,
        6 => x - z,
        7 => -x - z,
        8 => y + z,
        9 => -y + z,
        10 => y - z,
        11 => -y - z,
        12 => y + x,
        13 => -y + z,
        14 => y - x,
        _ => -y - z,
    }
}

/// Evaluates all 8 Perlin cube corners + trilinear interpolation simultaneously in ONE AVX-512F ZMM register!
/// Uses `vpermt2pd` for zero-branch, zero-domain-crossing exact IEEE-754 f64 gradient dot products.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn perlin_8corners_avx512_f64(
    h000: u8, h100: u8, h010: u8, h110: u8,
    h001: u8, h101: u8, h011: u8, h111: u8,
    fx_r: f64, fy_r: f64, fz_r: f64,
    u: f64, v: f64, w: f64,
) -> f64 {
    use std::arch::x86_64::*;

    let fx1 = fx_r - 1.0;
    let fy1 = fy_r - 1.0;
    let fz1 = fz_r - 1.0;

    let idx = _mm512_set_epi64(
        (h111 & 15) as i64,
        (h011 & 15) as i64,
        (h101 & 15) as i64,
        (h001 & 15) as i64,
        (h110 & 15) as i64,
        (h010 & 15) as i64,
        (h100 & 15) as i64,
        (h000 & 15) as i64,
    );

    let gx = _mm512_permutex2var_pd(
        _mm512_load_pd(GRAD_X_LO_F64.0.as_ptr()),
        idx,
        _mm512_load_pd(GRAD_X_HI_F64.0.as_ptr()),
    );
    let gy = _mm512_permutex2var_pd(
        _mm512_load_pd(GRAD_Y_LO_F64.0.as_ptr()),
        idx,
        _mm512_load_pd(GRAD_Y_HI_F64.0.as_ptr()),
    );
    let gz = _mm512_permutex2var_pd(
        _mm512_load_pd(GRAD_Z_LO_F64.0.as_ptr()),
        idx,
        _mm512_load_pd(GRAD_Z_HI_F64.0.as_ptr()),
    );

    let v_dx = _mm512_set_pd(fx1, fx_r, fx1, fx_r, fx1, fx_r, fx1, fx_r);
    let v_dy = _mm512_set_pd(fy1, fy1, fy_r, fy_r, fy1, fy1, fy_r, fy_r);
    let v_dz = _mm512_set_pd(fz1, fz1, fz1, fz1, fz_r, fz_r, fz_r, fz_r);

    let n = _mm512_fmadd_pd(gz, v_dz, _mm512_fmadd_pd(gy, v_dy, _mm512_mul_pd(gx, v_dx)));

    // Split even lanes [n000, n010, n001, n011] and odd lanes [n100, n110, n101, n111]
    let perm = _mm512_set_epi64(7, 5, 3, 1, 6, 4, 2, 0);
    let eo = _mm512_permutexvar_pd(perm, n);
    let n_e = _mm512_castpd512_pd256(eo);
    let n_o = _mm512_extractf64x4_pd::<1>(eo);

    let x4 = _mm256_fmadd_pd(_mm256_set1_pd(u), _mm256_sub_pd(n_o, n_e), n_e);
    let x_lo = _mm256_castpd256_pd128(x4);
    let x_hi = _mm256_extractf128_pd::<1>(x4);
    let y_e = _mm_unpacklo_pd(x_lo, x_hi);
    let y_o = _mm_unpackhi_pd(x_lo, x_hi);
    let y2 = _mm_fmadd_pd(_mm_set1_pd(v), _mm_sub_pd(y_o, y_e), y_e);

    let y0 = _mm_cvtsd_f64(y2);
    let y1 = _mm_cvtsd_f64(_mm_unpackhi_pd(y2, y2));
    w.mul_add(y1 - y0, y0)
}

#[derive(Clone)]
pub struct ImprovedNoise {
    pub p: [u8; 256],
    /// Precomputed `p[(p[ix] + int_y0) & 255]` and `p[(p[ix] + int_y0 + 1) & 255]` — eliminates
    /// the entire 1st level of pointer chasing in fixed-Y (`y = 0`) sampling!
    pub py0: [u8; 256],
    pub py1: [u8; 256],
    pub xo: f64,
    pub yo: f64,
    pub zo: f64,
    pub int_y0: i32,
    pub frac_y0: f64,
    pub fy0: f64,
    pub frac_y0_f32: f32,
    pub fy0_f32: f32,
    pub int_z0: i32,
    pub frac_z0: f64,
    pub fz0: f64,
}

impl ImprovedNoise {
    pub fn init(mut rng: Xrsr) -> Self {
        let xo = rng.next_double() * 256.0;
        let yo = rng.next_double() * 256.0;
        let zo = rng.next_double() * 256.0;
        let mut p = [0u8; 256];
        for i in 0..256 {
            p[i] = i as u8;
        }
        for i in 0..255 {
            let j = rng.next_int_bound((256 - i) as u32) as usize;
            p.swap(i, i + j);
        }
        let iy = yo.floor();
        let dy = yo - iy;
        let fy = smoothstep_f64(dy);
        let int_y0 = iy as i32;
        let iz = zo.floor();
        let dz = zo - iz;
        let fz = smoothstep_f64(dz);
        let mut py0 = [0u8; 256];
        let mut py1 = [0u8; 256];
        for i in 0..256 {
            let px = p[i] as i32;
            py0[i] = p[((px + int_y0) & 255) as usize];
            py1[i] = p[((px + int_y0 + 1) & 255) as usize];
        }
        Self {
            p,
            py0,
            py1,
            xo,
            yo,
            zo,
            int_y0,
            frac_y0: dy,
            fy0: fy,
            frac_y0_f32: dy as f32,
            fy0_f32: fy as f32,
            int_z0: iz as i32,
            frac_z0: dz,
            fz0: fz,
        }
    }

    /// Exact f64 sample at y = 0 (precomputed `py0`/`py1` skips 1st-level permutation chase!).
    #[inline(always)]
    pub fn sample_y0_f64(&self, x: f64, z: f64) -> f64 {
        let xd = x + self.xo;
        let zd = z + self.zo;
        let ix = xd.floor() as i32;
        let iz = zd.floor() as i32;
        let fx_r = xd - ix as f64;
        let fz_r = zd - iz as f64;
        let fy_r = self.frac_y0;

        let ix0 = (ix & 255) as usize;
        let ix1 = ((ix + 1) & 255) as usize;
        let (h000, h100, h010, h110, h001, h101, h011, h111) = unsafe {
            let p00 = *self.py0.get_unchecked(ix0) as i32;
            let p01 = *self.py1.get_unchecked(ix0) as i32;
            let p10 = *self.py0.get_unchecked(ix1) as i32;
            let p11 = *self.py1.get_unchecked(ix1) as i32;
            let z0 = iz;
            let z1 = iz + 1;
            (
                *self.p.get_unchecked(((p00 + z0) & 255) as usize),
                *self.p.get_unchecked(((p10 + z0) & 255) as usize),
                *self.p.get_unchecked(((p01 + z0) & 255) as usize),
                *self.p.get_unchecked(((p11 + z0) & 255) as usize),
                *self.p.get_unchecked(((p00 + z1) & 255) as usize),
                *self.p.get_unchecked(((p10 + z1) & 255) as usize),
                *self.p.get_unchecked(((p01 + z1) & 255) as usize),
                *self.p.get_unchecked(((p11 + z1) & 255) as usize),
            )
        };

        let u = smoothstep_f64(fx_r);
        let v = self.fy0;
        let w = smoothstep_f64(fz_r);

        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx512f") {
                return unsafe {
                    perlin_8corners_avx512_f64(h000, h100, h010, h110, h001, h101, h011, h111, fx_r, fy_r, fz_r, u, v, w)
                };
            }
        }

        let fx1 = fx_r - 1.0;
        let fy1 = fy_r - 1.0;
        let fz1 = fz_r - 1.0;
        let n000 = grad_dot_f64(h000, fx_r, fy_r, fz_r);
        let n100 = grad_dot_f64(h100, fx1, fy_r, fz_r);
        let n010 = grad_dot_f64(h010, fx_r, fy1, fz_r);
        let n110 = grad_dot_f64(h110, fx1, fy1, fz_r);
        let n001 = grad_dot_f64(h001, fx_r, fy_r, fz1);
        let n101 = grad_dot_f64(h101, fx1, fy_r, fz1);
        let n011 = grad_dot_f64(h011, fx_r, fy1, fz1);
        let n111 = grad_dot_f64(h111, fx1, fy1, fz1);

        let x00 = u.mul_add(n100 - n000, n000);
        let x10 = u.mul_add(n110 - n010, n010);
        let x01 = u.mul_add(n101 - n001, n001);
        let x11 = u.mul_add(n111 - n011, n011);
        let y0 = v.mul_add(x10 - x00, x00);
        let y1 = v.mul_add(x11 - x01, x01);
        w.mul_add(y1 - y0, y0)
    }

    #[inline(always)]
    pub fn sample_3d_f64(&self, x: f64, y: f64, z: f64) -> f64 {
        if y == 0.0 {
            return self.sample_y0_f64(x, z);
        }
        let xd = x + self.xo;
        let yd = y + self.yo;
        let zd = z + self.zo;
        let ix = xd.floor() as i32;
        let iy = yd.floor() as i32;
        let iz = zd.floor() as i32;
        let fx_r = xd - ix as f64;
        let fy_r = yd - iy as f64;
        let fz_r = zd - iz as f64;

        let p = &self.p;
        let p0 = p[(ix & 255) as usize] as i32;
        let p1 = p[((ix + 1) & 255) as usize] as i32;
        let p00 = p[((p0 + iy) & 255) as usize] as i32;
        let p01 = p[((p0 + iy + 1) & 255) as usize] as i32;
        let p10 = p[((p1 + iy) & 255) as usize] as i32;
        let p11 = p[((p1 + iy + 1) & 255) as usize] as i32;

        let n000 = grad_dot_f64(p[((p00 + iz) & 255) as usize], fx_r, fy_r, fz_r);
        let n100 = grad_dot_f64(p[((p10 + iz) & 255) as usize], fx_r - 1.0, fy_r, fz_r);
        let n010 = grad_dot_f64(p[((p01 + iz) & 255) as usize], fx_r, fy_r - 1.0, fz_r);
        let n110 = grad_dot_f64(p[((p11 + iz) & 255) as usize], fx_r - 1.0, fy_r - 1.0, fz_r);
        let n001 = grad_dot_f64(p[((p00 + iz + 1) & 255) as usize], fx_r, fy_r, fz_r - 1.0);
        let n101 = grad_dot_f64(p[((p10 + iz + 1) & 255) as usize], fx_r - 1.0, fy_r, fz_r - 1.0);
        let n011 = grad_dot_f64(p[((p01 + iz + 1) & 255) as usize], fx_r, fy_r - 1.0, fz_r - 1.0);
        let n111 = grad_dot_f64(p[((p11 + iz + 1) & 255) as usize], fx_r - 1.0, fy_r - 1.0, fz_r - 1.0);

        let u = smoothstep_f64(fx_r);
        let v = smoothstep_f64(fy_r);
        let w = smoothstep_f64(fz_r);

        let x00 = u.mul_add(n100 - n000, n000);
        let x10 = u.mul_add(n110 - n010, n010);
        let x01 = u.mul_add(n101 - n001, n001);
        let x11 = u.mul_add(n111 - n011, n011);
        let y0 = v.mul_add(x10 - x00, x00);
        let y1 = v.mul_add(x11 - x01, x01);
        w.mul_add(y1 - y0, y0)
    }

    /// Exact f64 sample at z = 0 (fast path for NP_SHIFT at `(z, x, 0)` — skips `zd.floor` & `smoothstep(fz)`).
    #[inline(always)]
    pub fn sample_z0_f64(&self, x: f64, y: f64) -> f64 {
        let xd = x + self.xo;
        let yd = y + self.yo;
        let ix = xd.floor() as i32;
        let iy = yd.floor() as i32;
        let iz = self.int_z0;
        let fx_r = xd - ix as f64;
        let fy_r = yd - iy as f64;
        let fz_r = self.frac_z0;

        let (h000, h100, h010, h110, h001, h101, h011, h111) = unsafe {
            let p0 = *self.p.get_unchecked((ix & 255) as usize) as i32;
            let p1 = *self.p.get_unchecked(((ix + 1) & 255) as usize) as i32;
            let p00 = *self.p.get_unchecked(((p0 + iy) & 255) as usize) as i32;
            let p01 = *self.p.get_unchecked(((p0 + iy + 1) & 255) as usize) as i32;
            let p10 = *self.p.get_unchecked(((p1 + iy) & 255) as usize) as i32;
            let p11 = *self.p.get_unchecked(((p1 + iy + 1) & 255) as usize) as i32;
            (
                *self.p.get_unchecked(((p00 + iz) & 255) as usize),
                *self.p.get_unchecked(((p10 + iz) & 255) as usize),
                *self.p.get_unchecked(((p01 + iz) & 255) as usize),
                *self.p.get_unchecked(((p11 + iz) & 255) as usize),
                *self.p.get_unchecked(((p00 + iz + 1) & 255) as usize),
                *self.p.get_unchecked(((p10 + iz + 1) & 255) as usize),
                *self.p.get_unchecked(((p01 + iz + 1) & 255) as usize),
                *self.p.get_unchecked(((p11 + iz + 1) & 255) as usize),
            )
        };

        let u = smoothstep_f64(fx_r);
        let v = smoothstep_f64(fy_r);
        let w = self.fz0;

        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx512f") {
                return unsafe {
                    perlin_8corners_avx512_f64(h000, h100, h010, h110, h001, h101, h011, h111, fx_r, fy_r, fz_r, u, v, w)
                };
            }
        }

        let fx1 = fx_r - 1.0;
        let fy1 = fy_r - 1.0;
        let fz1 = fz_r - 1.0;
        let n000 = grad_dot_f64(h000, fx_r, fy_r, fz_r);
        let n100 = grad_dot_f64(h100, fx1, fy_r, fz_r);
        let n010 = grad_dot_f64(h010, fx_r, fy1, fz_r);
        let n110 = grad_dot_f64(h110, fx1, fy1, fz_r);
        let n001 = grad_dot_f64(h001, fx_r, fy_r, fz1);
        let n101 = grad_dot_f64(h101, fx1, fy_r, fz1);
        let n011 = grad_dot_f64(h011, fx_r, fy1, fz1);
        let n111 = grad_dot_f64(h111, fx1, fy1, fz1);

        let x00 = u.mul_add(n100 - n000, n000);
        let x10 = u.mul_add(n110 - n010, n010);
        let x01 = u.mul_add(n101 - n001, n001);
        let x11 = u.mul_add(n111 - n011, n011);
        let y0 = v.mul_add(x10 - x00, x00);
        let y1 = v.mul_add(x11 - x01, x01);
        w.mul_add(y1 - y0, y0)
    }

    /// Evaluates 16 evenly spaced horizontal points `x0 + k * dx` at fixed `z` (y = 0)
    /// and accumulates `val * scale` into `acc[0..16]`.
    /// Uses fixed-Y affine corner reduction + X-cell caching + 16-wide AVX-512 FMA!
    #[inline(always)]
    pub fn accum_row_16_f32(&self, x0: f64, dx: f64, z: f64, scale: f32, acc: &mut [f32; 16]) {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx512f") {
                unsafe {
                    self.accum_row_16_avx512(x0, dx, z, scale, acc);
                }
                return;
            }
        }
        let zd = z + self.zo;
        let iz = zd.floor() as i32;
        let fz_r = (zd - iz as f64) as f32;
        let w = smoothstep_f32(fz_r);
        let iy = self.int_y0;
        let fy_r = self.frac_y0_f32;
        let v = self.fy0_f32;
        let p = &self.p;

        for k in 0..16usize {
            let xd = x0 + (k as f64) * dx + self.xo;
            let ix = xd.floor() as i32;
            let fx_r = (xd - ix as f64) as f32;
            let p0 = p[(ix & 255) as usize] as i32;
            let p1 = p[((ix + 1) & 255) as usize] as i32;
            let p00 = p[((p0 + iy) & 255) as usize] as i32;
            let p01 = p[((p0 + iy + 1) & 255) as usize] as i32;
            let p10 = p[((p1 + iy) & 255) as usize] as i32;
            let p11 = p[((p1 + iy + 1) & 255) as usize] as i32;

            let n000 = grad_dot_f32(p[((p00 + iz) & 255) as usize], fx_r, fy_r, fz_r);
            let n100 = grad_dot_f32(p[((p10 + iz) & 255) as usize], fx_r - 1.0, fy_r, fz_r);
            let n010 = grad_dot_f32(p[((p01 + iz) & 255) as usize], fx_r, fy_r - 1.0, fz_r);
            let n110 = grad_dot_f32(p[((p11 + iz) & 255) as usize], fx_r - 1.0, fy_r - 1.0, fz_r);
            let n001 = grad_dot_f32(p[((p00 + iz + 1) & 255) as usize], fx_r, fy_r, fz_r - 1.0);
            let n101 = grad_dot_f32(p[((p10 + iz + 1) & 255) as usize], fx_r - 1.0, fy_r, fz_r - 1.0);
            let n011 = grad_dot_f32(p[((p01 + iz + 1) & 255) as usize], fx_r, fy_r - 1.0, fz_r - 1.0);
            let n111 = grad_dot_f32(p[((p11 + iz + 1) & 255) as usize], fx_r - 1.0, fy_r - 1.0, fz_r - 1.0);

            let u = smoothstep_f32(fx_r);
            let x00 = n000 + u * (n100 - n000);
            let x10 = n010 + u * (n110 - n010);
            let x01 = n001 + u * (n101 - n001);
            let x11 = n011 + u * (n111 - n011);
            let y0 = x00 + v * (x10 - x00);
            let y1 = x01 + v * (x11 - x01);
            acc[k] += (y0 + w * (y1 - y0)) * scale;
        }
    }

    /// 16-wide AVX-512 Perlin row evaluator using fixed-(Y, Z) affine reduction!
    /// Since BOTH `y = 0` (`v`, `fy_r`) AND `z` (`w`, `fz_r`) are constant along the entire row,
    /// all 8 cell corners collapse into JUST TWO affine linear functions of `fx`:
    ///     L(fx) = a0 * fx + b0   (left X face, pre-blended in Y and Z!)
    ///     R(fx) = a1 * (fx - 1) + b1 = a1 * fx + (b1 - a1)   (right X face!)
    ///     N(fx) = L(fx) + u(fx) * (R(fx) - L(fx))
    /// Each X-cell only computes 4 floats `(a0, b0, a1, c1)` ONCE per cell, then the entire 16-point
    /// AVX-512 body is ONLY 7 FMA instructions (no 8-corner hash arrays, no vpermps, no Y/Z lerps)!
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn accum_row_16_avx512(&self, x0: f64, dx: f64, z: f64, scale: f32, acc: &mut [f32; 16]) {
        use std::arch::x86_64::*;

        let zd = z + self.zo;
        let iz = zd.floor() as i32;
        let fz_r = (zd - iz as f64) as f32;
        let fz1 = fz_r - 1.0f32;
        let w = smoothstep_f32(fz_r);
        let w0 = 1.0f32 - w;

        let fy_r = self.frac_y0_f32;
        let fy1 = fy_r - 1.0f32;
        let v = self.fy0_f32;
        let v0 = 1.0f32 - v;

        // Pre-combine Y and Z blend weights for the 4 corners of an X face:
        let wy0z0 = v0 * w0;
        let wy1z0 = v * w0;
        let wy0z1 = v0 * w;
        let wy1z1 = v * w;
        let p = &self.p;

        #[inline(always)]
        fn face_affine(
            p: &[u8; 256],
            py0: &[u8; 256],
            py1: &[u8; 256],
            ix: i32,
            iz: i32,
            fy0: f32,
            fy1: f32,
            fz0: f32,
            fz1: f32,
            wy0z0: f32,
            wy1z0: f32,
            wy0z1: f32,
            wy1z1: f32,
        ) -> (f32, f32) {
            let (h00, h10, h01, h11) = unsafe {
                let i = (ix & 255) as usize;
                let p0 = *py0.get_unchecked(i) as i32;
                let p1 = *py1.get_unchecked(i) as i32;
                (
                    (*p.get_unchecked(((p0 + iz) & 255) as usize) & 15) as usize,
                    (*p.get_unchecked(((p1 + iz) & 255) as usize) & 15) as usize,
                    (*p.get_unchecked(((p0 + iz + 1) & 255) as usize) & 15) as usize,
                    (*p.get_unchecked(((p1 + iz + 1) & 255) as usize) & 15) as usize,
                )
            };

            let a = wy0z0 * GRAD_X[h00] + wy1z0 * GRAD_X[h10] + wy0z1 * GRAD_X[h01] + wy1z1 * GRAD_X[h11];
            let b = wy0z0 * (GRAD_Y[h00] * fy0 + GRAD_Z[h00] * fz0)
                + wy1z0 * (GRAD_Y[h10] * fy1 + GRAD_Z[h10] * fz0)
                + wy0z1 * (GRAD_Y[h01] * fy0 + GRAD_Z[h01] * fz1)
                + wy1z1 * (GRAD_Y[h11] * fy1 + GRAD_Z[h11] * fz1);
            (a, b)
        }

        let mut fx_arr = [0.0f32; 16];
        let mut a0_arr = [0.0f32; 16];
        let mut b0_arr = [0.0f32; 16];
        let mut a1_arr = [0.0f32; 16];
        let mut c1_arr = [0.0f32; 16];

        let mut prev_ix = i32::MIN;
        let mut cur_a0 = 0.0f32;
        let mut cur_b0 = 0.0f32;
        let mut cur_a1 = 0.0f32;
        let mut cur_c1 = 0.0f32;

        let py0 = &self.py0;
        let py1 = &self.py1;
        let xd0 = x0 + self.xo;
        for k in 0..16usize {
            let xd = xd0 + (k as f64) * dx;
            let ix = xd.floor() as i32;
            fx_arr[k] = (xd - ix as f64) as f32;
            if ix != prev_ix {
                if ix == prev_ix.wrapping_add(1) {
                    // Reuse previous right face as new left face!
                    cur_a0 = cur_a1;
                    cur_b0 = cur_c1 + cur_a1;
                } else {
                    let (a0, b0) = face_affine(p, py0, py1, ix, iz, fy_r, fy1, fz_r, fz1, wy0z0, wy1z0, wy0z1, wy1z1);
                    cur_a0 = a0;
                    cur_b0 = b0;
                }
                let (a1, b1) = face_affine(p, py0, py1, ix + 1, iz, fy_r, fy1, fz_r, fz1, wy0z0, wy1z0, wy0z1, wy1z1);
                cur_a1 = a1;
                cur_c1 = b1 - a1;
                prev_ix = ix;
            }
            a0_arr[k] = cur_a0;
            b0_arr[k] = cur_b0;
            a1_arr[k] = cur_a1;
            c1_arr[k] = cur_c1;
        }

        let v_fx = _mm512_loadu_ps(fx_arr.as_ptr());
        let v_a0 = _mm512_loadu_ps(a0_arr.as_ptr());
        let v_b0 = _mm512_loadu_ps(b0_arr.as_ptr());
        let v_a1 = _mm512_loadu_ps(a1_arr.as_ptr());
        let v_c1 = _mm512_loadu_ps(c1_arr.as_ptr());

        let left = _mm512_fmadd_ps(v_a0, v_fx, v_b0);
        let right = _mm512_fmadd_ps(v_a1, v_fx, v_c1);

        let fx2 = _mm512_mul_ps(v_fx, v_fx);
        let fx3 = _mm512_mul_ps(fx2, v_fx);
        let poly = _mm512_fmadd_ps(
            v_fx,
            _mm512_fmadd_ps(v_fx, _mm512_set1_ps(6.0), _mm512_set1_ps(-15.0)),
            _mm512_set1_ps(10.0),
        );
        let u = _mm512_mul_ps(fx3, poly);
        let res = _mm512_fmadd_ps(u, _mm512_sub_ps(right, left), left);

        let cur = _mm512_loadu_ps(acc.as_ptr());
        let out = _mm512_fmadd_ps(res, _mm512_set1_ps(scale), cur);
        _mm512_storeu_ps(acc.as_mut_ptr(), out);
    }
}

#[derive(Clone, Copy)]
pub struct OctaveSpec {
    pub input_factor: f64,
    pub value_factor: f64,
    pub hash: ForkHash,
}

pub fn make_cont_specs(large: bool, is_b: bool) -> [OctaveSpec; 9] {
    let first_octave: i32 = if large { -11 } else { -9 };
    let mut input_factor = 1.0 / ((1u32 << (-first_octave)) as f64);
    if is_b {
        input_factor *= INPUT_FACTOR_B;
    }
    let mut value_factor = (256.0 / 511.0) * CONT_ROOT_VALUE_FACTOR;
    let mut out = [OctaveSpec {
        input_factor: 0.0,
        value_factor: 0.0,
        hash: ForkHash { lo: 0, hi: 0 },
    }; 9];
    for i in 0..9 {
        out[i] = OctaveSpec {
            input_factor,
            value_factor: value_factor * CONT_AMPLITUDES[i],
            hash: HASH_OCTAVE[(first_octave + 12) as usize + i],
        };
        input_factor *= 2.0;
        value_factor *= 0.5;
    }
    out
}

/// Complete exact Minecraft 1.21 continentalness + shift sampler for a seed.
pub struct ExactClimate {
    pub cont_a: [ImprovedNoise; 9],
    pub cont_b: [ImprovedNoise; 9],
    pub spec_a: [OctaveSpec; 9],
    pub spec_b: [OctaveSpec; 9],
    pub shift_a: [ImprovedNoise; 3],
    pub shift_b: [ImprovedNoise; 3],
    pub shift_if_a: [f64; 3],
    pub shift_if_b: [f64; 3],
    pub shift_vf: [f64; 3],
}

impl ExactClimate {
    pub fn from_seed(seed: u64, large: bool) -> Self {
        let mut root = Xrsr::from_seed(seed);
        let seed_fork = root.fork();

        let ch = if large { HASH_CONTINENTALNESS_LARGE } else { HASH_CONTINENTALNESS };
        let mut nr = Xrsr::from_fork(seed_fork, ch);
        let fa = nr.fork();
        let fb = nr.fork();
        let spec_a = make_cont_specs(large, false);
        let spec_b = make_cont_specs(large, true);
        let cont_a = std::array::from_fn(|i| ImprovedNoise::init(Xrsr::from_fork(fa, spec_a[i].hash)));
        let cont_b = std::array::from_fn(|i| ImprovedNoise::init(Xrsr::from_fork(fb, spec_b[i].hash)));

        let mut sr = Xrsr::from_fork(seed_fork, HASH_OFFSET);
        let sfa = sr.fork();
        let sfb = sr.fork();
        let s_base_vf = (8.0 / 15.0) * SHIFT_ROOT_VALUE_FACTOR;
        let shift_if_a = [0.125, 0.25, 0.5];
        let shift_if_b = [
            0.125 * INPUT_FACTOR_B,
            0.25 * INPUT_FACTOR_B,
            0.5 * INPUT_FACTOR_B,
        ];
        let shift_vf = [s_base_vf, s_base_vf * 0.5, s_base_vf * 0.25];
        let shift_a = std::array::from_fn(|i| ImprovedNoise::init(Xrsr::from_fork(sfa, HASH_OCTAVE[9 + i])));
        let shift_b = std::array::from_fn(|i| ImprovedNoise::init(Xrsr::from_fork(sfb, HASH_OCTAVE[9 + i])));

        Self {
            cont_a,
            cont_b,
            spec_a,
            spec_b,
            shift_a,
            shift_b,
            shift_if_a,
            shift_if_b,
            shift_vf,
        }
    }

    #[inline(always)]
    pub fn sample_shift_y0(&self, x: f64, z: f64) -> f64 {
        let mut v = 0.0;
        for i in 0..3 {
            let ifa = self.shift_if_a[i];
            let ifb = self.shift_if_b[i];
            let sa = self.shift_a[i].sample_y0_f64(x * ifa, z * ifa);
            let sb = self.shift_b[i].sample_y0_f64(x * ifb, z * ifb);
            v = (sa + sb).mul_add(self.shift_vf[i], v);
        }
        v
    }

    #[inline(always)]
    pub fn sample_shift_z0(&self, x: f64, y: f64) -> f64 {
        let mut v = 0.0;
        for i in 0..3 {
            let ifa = self.shift_if_a[i];
            let ifb = self.shift_if_b[i];
            let sa = self.shift_a[i].sample_z0_f64(x * ifa, y * ifa);
            let sb = self.shift_b[i].sample_z0_f64(x * ifb, y * ifb);
            v = (sa + sb).mul_add(self.shift_vf[i], v);
        }
        v
    }

    /// Exact Minecraft 1.21 mushroom_fields test at 1:4 biome coordinates (qx, qz),
    /// accelerated by precomputed `py0`/`py1`, specialized `y=0`/`z=0` shift samplers,
    /// and exact Bernstein polynomial tail bounds (zero approximation!).
    #[inline(always)]
    pub fn is_mushroom_fields(&self, qx: i32, qz: i32) -> bool {
        let x = qx as f64;
        let z = qz as f64;
        let px = self.sample_shift_y0(x, z).mul_add(4.0, x);
        let pz = self.sample_shift_z0(z, x).mul_add(4.0, z);

        // Octaves 0..2 (6 octaves)
        let mut v = 0.0;
        for i in 0..3 {
            let sa = &self.spec_a[i];
            let sb = &self.spec_b[i];
            v += self.cont_a[i].sample_y0_f64(px * sa.input_factor, pz * sa.input_factor) * sa.value_factor;
            v += self.cont_b[i].sample_y0_f64(px * sb.input_factor, pz * sb.input_factor) * sb.value_factor;
        }
        if v >= -1.05 + TAIL_BOUND_3_8 {
            return false;
        }
        if v < -1.05 - TAIL_BOUND_3_8 {
            return true;
        }

        // Octaves 3..4 (4 octaves)
        for i in 3..5 {
            let sa = &self.spec_a[i];
            let sb = &self.spec_b[i];
            v += self.cont_a[i].sample_y0_f64(px * sa.input_factor, pz * sa.input_factor) * sa.value_factor;
            v += self.cont_b[i].sample_y0_f64(px * sb.input_factor, pz * sb.input_factor) * sb.value_factor;
        }
        if v >= -1.05 + TAIL_BOUND_5_8 {
            return false;
        }
        if v < -1.05 - TAIL_BOUND_5_8 {
            return true;
        }

        // Octaves 5..8 (only evaluated in the narrow [-1.141265, -0.958735) coastal band!)
        for i in 5..9 {
            let sa = &self.spec_a[i];
            let sb = &self.spec_b[i];
            v += self.cont_a[i].sample_y0_f64(px * sa.input_factor, pz * sa.input_factor) * sa.value_factor;
            v += self.cont_b[i].sample_y0_f64(px * sb.input_factor, pz * sb.input_factor) * sb.value_factor;
        }
        ((10000.0f32 * (v as f32)) as i64) <= -10500
    }

    /// Mathematically exact 4x4 quart macro-tile classifier (`[qx0..qx0+3] x [qz0..qz0+3]`).
    /// Evaluates ONLY unshifted octaves 0..3 (8 octaves) at tile center `(qx0+1.5, qz0+1.5)`:
    /// - Returns `1` iff ALL 16 cells are provably mushroom_fields (`v03 < -1.05 - TILE_4X4_BOUND_0_3`)
    /// - Returns `-1` iff ALL 16 cells are provably NOT mushroom_fields (`v03 >= -1.05 + TILE_4X4_BOUND_0_3`)
    /// - Returns `0` otherwise (coastal / mixed tile — evaluate exact per-cell `is_mushroom_fields`).
    #[inline(always)]
    pub fn classify_4x4_tile(&self, qx0: i32, qz0: i32) -> i8 {
        let cx = qx0 as f64 + 1.5;
        let cz = qz0 as f64 + 1.5;
        let mut v = 0.0;
        for i in 0..4 {
            let sa = &self.spec_a[i];
            let sb = &self.spec_b[i];
            v += self.cont_a[i].sample_y0_f64(cx * sa.input_factor, cz * sa.input_factor) * sa.value_factor;
            v += self.cont_b[i].sample_y0_f64(cx * sb.input_factor, cz * sb.input_factor) * sb.value_factor;
        }
        if v < -1.05 - TILE_4X4_BOUND_0_3 {
            return 1;
        }
        if v >= -1.05 + TILE_4X4_BOUND_0_3 {
            return -1;
        }
        // Add octave 4 (2 octaves) to tighten exact certificate from -1.667 -> -1.583!
        let sa = &self.spec_a[4];
        let sb = &self.spec_b[4];
        v += self.cont_a[4].sample_y0_f64(cx * sa.input_factor, cz * sa.input_factor) * sa.value_factor;
        v += self.cont_b[4].sample_y0_f64(cx * sb.input_factor, cz * sb.input_factor) * sb.value_factor;
        if v < -1.05 - TILE_4X4_BOUND_0_4 {
            1
        } else if v >= -1.05 + TILE_4X4_BOUND_0_4 {
            -1
        } else {
            0
        }
    }
}
