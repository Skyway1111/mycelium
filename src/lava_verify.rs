//! Safe Rust FFI bindings to the exact Minecraft 1.18–26.3 Overworld Underground Lava Sea verifier
//! (`csrc/lava_bridge.c`), plus 9-copy periodic (`21,692,416` blocks) world-border optimization.

pub const LAVA_PERIOD: i64 = 21_692_416; // 256 * 256 * 331
pub const WORLD_BORDER: i64 = 29_990_000;

/// Official records from https://youtu.be/0Rf4HvqSmzo ("Finding the Biggest Lava Lake in Minecraft").
pub const WR_VIDEO_VOLUME: u64 = 411_513;
pub const WR_VIDEO_OPEN: u64 = 112_000;
pub const WR_VIDEO_LENGTH: f64 = 1_012.0;
pub const WR_VIDEO_SQUARE80: i32 = 315;

/// Single source of truth for the 4 Underground Lava Sea leaderboard categories (engine, HTTP API, GUI).
#[derive(Clone, Copy, Debug)]
pub struct LavaCategory {
    pub slug: &'static str,
    pub name: &'static str,
    pub ascii_name: &'static str,
    pub wr_target: u64,
    pub ref_idx: usize,
}

pub const LAVA_CATEGORIES: [LavaCategory; 4] = [
    LavaCategory { slug: "lava_volume", name: "Lava Sea · Volume", ascii_name: "Lava Sea · Volume", wr_target: WR_VIDEO_VOLUME, ref_idx: 0 },
    LavaCategory { slug: "lava_open", name: "Lava Sea · Open Lava", ascii_name: "Lava Sea · Open Lava", wr_target: WR_VIDEO_OPEN, ref_idx: 0 },
    LavaCategory { slug: "lava_length", name: "Lava Sea · Length", ascii_name: "Lava Sea · Length", wr_target: WR_VIDEO_LENGTH as u64, ref_idx: 1 },
    LavaCategory { slug: "lava_square80", name: "Lava Sea · ≥80% Square", ascii_name: "Lava Sea · >=80% Square", wr_target: WR_VIDEO_SQUARE80 as u64, ref_idx: 2 },
];

pub struct LavaReference {
    pub label: &'static str,
    pub seed: i64,
    pub x: i32,
    pub z: i32,
}

pub const VIDEO_RECORDS: &[LavaReference] = &[
    LavaReference { label: "LONGEST (1012b, 219k vol)", seed: -7731308136120998468, x: -1746433, z: 4080301 },
    LavaReference { label: "BIGGEST (411,513 vol, ~112k open)", seed: -6927795221712720884, x: 9230406, z: 9121965 },
    LavaReference { label: "SQUARE (315x315 >=80% open)", seed: 185191723018981078, x: 6102954, z: 2321243 },
];

pub const VOLUME_REFERENCE: LavaReference = LavaReference {
    label: "631K reference",
    seed: 7935009823625778,
    x: 14392959,
    z: -10433984,
};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct LavaExactResult {
    pub seed: i64,
    pub best_x: i32,
    pub best_z: i32,
    pub volume: u64,
    pub open_lava: u64,
    pub surf_m55: u64,
    pub diameter: f64,
    pub square80: i32,
    pub sq_x: i32,
    pub sq_z: i32,
    pub bbox_w: i32,
    pub bbox_h: i32,
    pub clipped: i32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct LavaCoarseResult {
    pub est_volume: u64,
    pub est_open: u64,
    pub est_diam: f64,
    pub est_sq: i32,
    pub best_x: i32,
    pub best_z: i32,
}

extern "C" {
    fn lava_coarse_check(
        seed: u64,
        cx: i32,
        cz: i32,
        out_est_open: *mut u64,
        out_est_diam: *mut f64,
        out_est_sq: *mut i32,
        out_best_x: *mut i32,
        out_best_z: *mut i32,
    ) -> u64;

    fn lava_measure_exact(
        seed: u64,
        cx: i32,
        cz: i32,
        init_radius: i32,
        out: *mut LavaExactResult,
    ) -> i32;
}

pub fn coarse_check(seed: u64, cx: i32, cz: i32) -> LavaCoarseResult {
    let mut r = LavaCoarseResult {
        best_x: cx,
        best_z: cz,
        ..Default::default()
    };
    unsafe {
        r.est_volume = lava_coarse_check(
            seed,
            cx,
            cz,
            &mut r.est_open,
            &mut r.est_diam,
            &mut r.est_sq,
            &mut r.best_x,
            &mut r.best_z,
        );
    }
    r
}

pub fn measure_exact(seed: u64, cx: i32, cz: i32, init_radius: i32) -> Option<LavaExactResult> {
    let mut out = LavaExactResult::default();
    let ok = unsafe { lava_measure_exact(seed, cx, cz, init_radius, &mut out) };
    if ok != 0 && out.volume > 0 {
        Some(out)
    } else {
        None
    }
}

/// Checks all periodic copies `(cx + kx * 21,692,416, cz + kz * 21,692,416)` within `±29.99M`
/// (up to 9 copies!). `cave_cheese` and `cave_layer` are identically periodic with period 21,692,416,
/// while `pillars`, `entrances`, `spaghetti`, `noodle`, and `sloped_cheese` vary across copies —
/// giving up to 9 free rerolls per mega-basin!
pub fn measure_exact_all_copies(seed: u64, cx: i32, cz: i32, init_radius: i32) -> Vec<LavaExactResult> {
    // Normalize into [-LAVA_PERIOD/2, +LAVA_PERIOD/2]
    let bx = ((cx as i64).rem_euclid(LAVA_PERIOD) + LAVA_PERIOD / 2) % LAVA_PERIOD - LAVA_PERIOD / 2;
    let bz = ((cz as i64).rem_euclid(LAVA_PERIOD) + LAVA_PERIOD / 2) % LAVA_PERIOD - LAVA_PERIOD / 2;

    let mut xs = Vec::with_capacity(3);
    let mut zs = Vec::with_capacity(3);
    for k in -2i64..=2i64 {
        let x = bx + k * LAVA_PERIOD;
        if x.abs() <= WORLD_BORDER {
            xs.push(x as i32);
        }
        let z = bz + k * LAVA_PERIOD;
        if z.abs() <= WORLD_BORDER {
            zs.push(z as i32);
        }
    }

    let mut results = Vec::with_capacity(xs.len() * zs.len());
    for &x in &xs {
        for &z in &zs {
            if let Some(res) = measure_exact(seed, x, z, init_radius) {
                results.push(res);
            }
        }
    }
    results
}
